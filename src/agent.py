"""Tabular Q-learning policy for the compact Snake state representation."""
from __future__ import annotations
import json
import os
import random
from collections import defaultdict
from typing import Any

class QLearningAgent:
    def __init__(self,learning_rate:float=.12,discount:float=.92,epsilon:float=1.0,epsilon_min:float=.04,epsilon_decay:float=.995,seed:int|None=None):
        self.learning_rate=learning_rate; self.discount=discount; self.epsilon=epsilon
        self.epsilon_min=epsilon_min; self.epsilon_decay=epsilon_decay
        self.random=random.Random(seed); self.q=defaultdict(lambda:[0.0,0.0,0.0]); self.updates=0

    def act(self,state:int,explore:bool=True)->int:
        if explore and self.random.random()<self.epsilon:return self.random.randrange(3)
        values=self.q[str(state)]
        best=max(values)
        choices=[i for i,value in enumerate(values) if value==best]
        return self.random.choice(choices)

    def learn(self,state:int,action:int,reward:float,next_state:int,done:bool)->None:
        current=self.q[str(state)][action]
        target=reward if done else reward+self.discount*max(self.q[str(next_state)])
        self.q[str(state)][action]=current+self.learning_rate*(target-current)
        self.updates+=1

    def decay(self)->None:self.epsilon=max(self.epsilon_min,self.epsilon*self.epsilon_decay)

    def save(self,path:str)->None:
        os.makedirs(os.path.dirname(os.path.abspath(path)),exist_ok=True)
        with open(path,"w",encoding="utf-8") as target:
            json.dump({"version":1,"algorithm":"q-learning","state_features":11,"actions":["left","straight","right"],"q_table":dict(self.q)},target)

    @classmethod
    def load(cls,path:str)->"QLearningAgent":
        with open(path,encoding="utf-8") as source:data=json.load(source)
        if data.get("algorithm")!="q-learning" or data.get("state_features")!=11:raise ValueError("Unsupported policy artifact format")
        agent=cls(epsilon=0)
        for key,values in data["q_table"].items():
            if len(values)!=3:raise ValueError("Invalid action vector in policy")
            agent.q[str(key)]=[float(v) for v in values]
        return agent

    def summary(self)->dict[str,Any]:return {"algorithm":"tabular_q_learning","known_states":len(self.q),"updates":self.updates,"epsilon":round(self.epsilon,4)}
