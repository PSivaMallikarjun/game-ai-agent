from __future__ import annotations
import logging
import secrets
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends,FastAPI,Header,HTTPException,Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel,Field
from prometheus_client import CONTENT_TYPE_LATEST,Counter,Histogram,generate_latest
from starlette.responses import Response

from .agent import QLearningAgent
from .config import get_settings
from .game import SnakeEnv
from .store import RunStore
from .training import TrainingManager

logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(name)s %(message)s")
settings=get_settings()
RUNS=Counter("gameai_training_runs_total","Training runs started")
REQUESTS=Counter("gameai_api_requests_total","Game AI requests",["route"])
LATENCY=Histogram("gameai_episode_duration_seconds","Episode duration",buckets=(.01,.05,.1,.25,.5,1,2,5))

class TrainingConfig(BaseModel):
    episodes:int=Field(default=400,ge=1)
    board_size:int=Field(default=12,ge=8,le=24)
    learning_rate:float=Field(default=.12,gt=0,le=1)
    discount:float=Field(default=.92,ge=0,le=1)
    epsilon:float=Field(default=1.0,ge=0,le=1)
    epsilon_min:float=Field(default=.04,ge=0,le=1)
    epsilon_decay:float=Field(default=.995,gt=0,le=1)
    seed:int=Field(default=42,ge=0,le=2**31-1)
    max_steps:int=Field(default=400,ge=100,le=5000)
    frame_stride:int=Field(default=4,ge=1,le=25)
    checkpoint_every:int=Field(default=1,ge=1,le=100)

    def validated(self):
        if self.epsilon_min>self.epsilon:raise ValueError("epsilon_min cannot exceed initial epsilon")
        return self.model_dump()

class TrainRequest(BaseModel):
    config:TrainingConfig=TrainingConfig()

class EvaluateRequest(BaseModel):
    games:int=Field(default=10,ge=1,le=100)
    board_size:int=Field(default=12,ge=8,le=24)
    max_steps:int=Field(default=400,ge=100,le=5000)
    seed:int=Field(default=1000,ge=0,le=2**31-1)

@asynccontextmanager
async def lifespan(app:FastAPI):
    app.state.store=RunStore(settings.database_path)
    app.state.training=TrainingManager(settings,app.state.store)
    yield

app=FastAPI(title="Game AI Lab API",version="1.0.0",lifespan=lifespan,
            description="Train, inspect, and evaluate reinforcement-learning game agents.")
if settings.cors_origins:
    app.add_middleware(CORSMiddleware,allow_origins=[v.strip() for v in settings.cors_origins.split(",") if v.strip()],
                       allow_methods=["GET","POST"],allow_headers=["Authorization","Content-Type"])

def authenticate(authorization:Annotated[str|None,Header()]=None)->None:
    if settings.api_key:
        token=authorization.removeprefix("Bearer ") if authorization else ""
        if not secrets.compare_digest(token,settings.api_key):raise HTTPException(status_code=401,detail="Invalid API token")

@app.get("/health/live",tags=["operations"])
def live():return {"status":"ok"}

@app.get("/health/ready",tags=["operations"])
def ready():return {"status":"ok","training_active":bool(app.state.training.active_run)}

@app.get("/metrics",include_in_schema=False)
def metrics():return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)

@app.post("/v1/training",dependencies=[Depends(authenticate)],tags=["training"])
def start_training(request:TrainRequest):
    try:config=request.config.validated()
    except ValueError as exc:raise HTTPException(status_code=422,detail=str(exc)) from exc
    if config["episodes"]>settings.max_episodes:raise HTTPException(status_code=422,detail=f"Episode limit is {settings.max_episodes}")
    if config["board_size"]>settings.max_board_size:raise HTTPException(status_code=422,detail=f"Board size limit is {settings.max_board_size}")
    try:
        run=app.state.training.start(config);RUNS.inc();REQUESTS.labels(route="start_training").inc();return run
    except RuntimeError as exc:raise HTTPException(status_code=409,detail=str(exc)) from exc

@app.get("/v1/training",dependencies=[Depends(authenticate)],tags=["training"])
def list_training(limit:int=Query(default=20,ge=1,le=100)):
    REQUESTS.labels(route="list_training").inc();return {"runs":app.state.store.recent(limit)}

@app.get("/v1/training/{run_id}",dependencies=[Depends(authenticate)],tags=["training"])
def get_training(run_id:str):
    run=app.state.store.get(run_id)
    if not run:raise HTTPException(status_code=404,detail="Training run not found")
    return run

@app.post("/v1/training/{run_id}/stop",dependencies=[Depends(authenticate)],tags=["training"])
def stop_training(run_id:str):
    run=app.state.training.stop(run_id)
    if not run:raise HTTPException(status_code=404,detail="Training run not found")
    return run

@app.get("/v1/policy",dependencies=[Depends(authenticate)],tags=["policy"])
def policy_status():
    import os
    if not os.path.exists(settings.model_path):return {"available":False,"path":settings.model_path}
    agent=QLearningAgent.load(settings.model_path)
    return {"available":True,"path":settings.model_path,**agent.summary()}

@app.post("/v1/policy/evaluate",dependencies=[Depends(authenticate)],tags=["policy"])
def evaluate(request:EvaluateRequest):
    import os
    if not os.path.exists(settings.model_path):raise HTTPException(status_code=409,detail="Train a policy before evaluation")
    agent=QLearningAgent.load(settings.model_path);scores=[];steps=[];total_reward=0
    for index in range(request.games):
        env=SnakeEnv(request.board_size,seed=request.seed+index,max_steps=request.max_steps);state=env.reset();reward=0
        with LATENCY.time():
            while not env.done:
                result=env.step(agent.act(state,explore=False));state=result.state;reward+=result.reward
        scores.append(env.score);steps.append(env.steps);total_reward+=reward
    REQUESTS.labels(route="evaluate").inc()
    return {"games":request.games,"average_score":round(sum(scores)/len(scores),2),"best_score":max(scores),"average_steps":round(sum(steps)/len(steps),1),"average_reward":round(total_reward/request.games,2),"scores":scores,"policy":agent.summary()}
