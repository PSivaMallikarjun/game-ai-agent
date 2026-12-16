"""Single-process background training manager; persist snapshots after each episode."""
from __future__ import annotations
import threading
import time
import uuid
from collections import deque
from typing import Any

from .agent import QLearningAgent
from .config import Settings
from .game import SnakeEnv
from .store import RunStore

class TrainingManager:
    def __init__(self,settings:Settings,store:RunStore):
        self.settings=settings;self.store=store;self.lock=threading.Lock();self.stop_flags:dict[str,threading.Event]={};self.active_run:str|None=None

    def start(self,config:dict[str,Any])->dict[str,Any]:
        with self.lock:
            if self.active_run:raise RuntimeError("A training run is already in progress")
            run_id=str(uuid.uuid4());now=time.time()
            progress={"episode":0,"total_episodes":config["episodes"],"average_reward":0,"best_score":0,"epsilon":config["epsilon"],"elapsed_seconds":0,"metrics":[],"latest_episode":None,"model_saved":False,"updated_at":now}
            self.store.create({"run_id":run_id,"created_at":now,"updated_at":now,"status":"queued","config":config,"progress":progress})
            stop=threading.Event();self.stop_flags[run_id]=stop;self.active_run=run_id
            thread=threading.Thread(target=self._train,args=(run_id,config,stop),daemon=True,name=f"qtrain-{run_id[:8]}")
            thread.start()
            return self.store.get(run_id) or {}

    def stop(self,run_id:str)->dict[str,Any]|None:
        with self.lock:flag=self.stop_flags.get(run_id)
        if flag:flag.set()
        return self.store.get(run_id)

    def _train(self,run_id:str,config:dict[str,Any],stop:threading.Event)->None:
        started=time.monotonic();agent=QLearningAgent(config["learning_rate"],config["discount"],config["epsilon"],config["epsilon_min"],config["epsilon_decay"],config["seed"])
        history:deque[float]=deque(maxlen=50);metrics=[];best=0;status="completed";progress={}
        self._save(run_id,"running",{"episode":0,"total_episodes":config["episodes"],"average_reward":0,"best_score":0,"epsilon":agent.epsilon,"elapsed_seconds":0,"metrics":metrics,"latest_episode":None,"model_saved":False,"updated_at":time.time()})
        try:
            for episode in range(1,config["episodes"]+1):
                if stop.is_set():status="stopped";break
                env=SnakeEnv(config["board_size"],seed=config["seed"]+episode,max_steps=config["max_steps"])
                state=env.reset();total_reward=0.0;frames=[env.snapshot()]
                while not env.done:
                    action=agent.act(state)
                    result=env.step(action);agent.learn(state,action,result.reward,result.state,result.done)
                    state=result.state;total_reward+=result.reward
                    if env.steps%max(1,config["frame_stride"])==0 or result.done:frames.append(env.snapshot())
                agent.decay();history.append(total_reward);best=max(best,env.score)
                metric={"episode":episode,"reward":round(total_reward,2),"score":env.score,"steps":env.steps,"average_reward":round(sum(history)/len(history),2),"epsilon":round(agent.epsilon,4)}
                metrics.append(metric);metrics=metrics[-120:]
                progress={"episode":episode,"total_episodes":config["episodes"],"average_reward":metric["average_reward"],"best_score":best,"epsilon":agent.epsilon,"elapsed_seconds":round(time.monotonic()-started,1),"metrics":metrics,"latest_episode":{"...":None},"model_saved":False,"updated_at":time.time()}
                # UI animation is bounded to keep DB snapshots small.
                progress["latest_episode"]={"episode":episode,"seed":config["seed"]+episode,"score":env.score,"steps":env.steps,"reward":round(total_reward,2),"reason":env.reason,"frames":frames[-100:]}
                if episode%config["checkpoint_every"]==0 or episode==1:self._save(run_id,"running",progress)
            if status=="completed" and stop.is_set():status="stopped"
            if status=="completed":
                agent.save(self.settings.model_path)
                progress["model_saved"]=True
                progress["policy"]={**agent.summary(),"path":self.settings.model_path}
            progress["elapsed_seconds"]=round(time.monotonic()-started,1);progress["updated_at"]=time.time()
            self._save(run_id,status,progress)
        except Exception as exc:
            status="failed";progress.update({"error":str(exc),"updated_at":time.time(),"elapsed_seconds":round(time.monotonic()-started,1)})
            self._save(run_id,status,progress)
        finally:
            with self.lock:
                self.stop_flags.pop(run_id,None)
                if self.active_run==run_id:self.active_run=None

    def _save(self,run_id:str,status:str,progress:dict[str,Any])->None:
        self.store.update(run_id,status,progress)
