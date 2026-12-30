import numpy as np
from collections import deque
from copy import deepcopy
class Path:
    def __init__(self,j,prior,policy):
        self.j=j;self.m=deepcopy(prior);self.policy=deepcopy(policy)
        self.buf=deque(maxlen=40)
    def decide(self,t,p,state,goal,weights,coin,random):
        if t%32==0:
            w,d,path,_=self.m.fit()
            self.w=w if self.j==5 else path(d(slice(None)))
        body,_=self.policy.issue(p,np.tile(state,(8,1)),0)
        x=np.hstack(p)
        pred=(x-x.mean(0))@self.w@weights.ravel()
        greedy=int(pred.argmax())
        if t%4==0 or self.j==4:choice=int((body@goal).argmax())
        else:choice=random if coin else greedy
        a=None
        if t%4 and self.j not in (3,4):
            if self.j in (0,5):a=x[choice]-.75*x[greedy]-.25*x.mean(0)
            elif self.j==1 or coin:a=x[choice]
        self.pending=(choice,a)
        return choice,pred,body
    def update(self,state,y):
        choice,a=self.pending
        self.policy.learn(choice,state)
        self.buf.append((a,y))
        if len(self.buf)==40 and self.buf[0][0] is not None:
            self.m.add(self.buf[0][0],np.concatenate([v for _,v in self.buf]))
