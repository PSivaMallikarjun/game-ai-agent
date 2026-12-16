"""Deterministic, headless Snake environment used for RL training and evaluation."""
from __future__ import annotations
import random
from dataclasses import dataclass

Point=tuple[int,int]

@dataclass
class Step:
    state: int
    reward: float
    done: bool
    ate_food: bool
    reason: str | None


class SnakeEnv:
    # Actions are relative: turn left, continue straight, turn right.
    DIRECTIONS=((0,-1),(1,0),(0,1),(-1,0))
    def __init__(self,size: int=12,seed: int|None=None,max_steps: int|None=None):
        self.size=size; self.random=random.Random(seed); self.max_steps=max_steps or size*size*3; self.reset()

    def reset(self)->int:
        mid=self.size//2
        self.snake=[(mid,mid),(mid-1,mid),(mid-2,mid)]
        self.direction=1; self.score=0; self.steps=0; self.done=False; self.reason=None
        self.food=self._spawn_food()
        return self.state()

    def _spawn_food(self)->Point:
        empty=[(x,y) for x in range(self.size) for y in range(self.size) if (x,y) not in self.snake]
        return self.random.choice(empty) if empty else self.snake[0]

    def _danger(self,relative:int)->bool:
        dx,dy=self.DIRECTIONS[(self.direction+relative)%4]
        head=self.snake[0]; nxt=(head[0]+dx,head[1]+dy)
        return nxt[0]<0 or nxt[0]>=self.size or nxt[1]<0 or nxt[1]>=self.size or nxt in self.snake[:-1]

    def state(self)->int:
        # Eleven binary features produce at most 2,048 discrete Q-table states.
        bits=[self._danger(0),self._danger(-1),self._danger(1),
              self.direction==3,self.direction==1,self.direction==0,self.direction==2,
              self.food[0]<self.snake[0][0],self.food[0]>self.snake[0][0],
              self.food[1]<self.snake[0][1],self.food[1]>self.snake[0][1]]
        code=0
        for bit in bits: code=(code<<1)|int(bit)
        return code

    def step(self,action:int)->Step:
        if self.done: return Step(self.state(),0,True,False,self.reason)
        self.direction=(self.direction+(action-1))%4
        dx,dy=self.DIRECTIONS[self.direction]; head=self.snake[0]; new=(head[0]+dx,head[1]+dy)
        self.steps+=1
        if new[0]<0 or new[0]>=self.size or new[1]<0 or new[1]>=self.size or new in self.snake[:-1]:
            self.done=True; self.reason="collision"
            return Step(self.state(),-10,True,False,self.reason)
        self.snake.insert(0,new)
        ate=new==self.food
        reward=-0.01
        if ate:
            self.score+=1; reward=10; self.food=self._spawn_food()
        else: self.snake.pop()
        if self.steps>=self.max_steps:
            self.done=True; self.reason="time_limit"
        return Step(self.state(),reward,self.done,ate,self.reason)

    def snapshot(self)->dict:
        return {"size":self.size,"snake":[list(p) for p in self.snake],"food":list(self.food),
                "score":self.score,"steps":self.steps,"direction":self.direction,"done":self.done,"reason":self.reason}
