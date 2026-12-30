import numpy as np
from collections import deque
from ..r473.clock import Clock

def counts(history,age,H=11):
    d=np.array(history or [1]);remaining=d[d>=age]-age+1
    if not len(remaining):remaining=np.array([1])
    p=np.bincount(np.minimum(remaining,H+1),minlength=H+2)[:H+1]/len(remaining)
    step=np.bincount(np.minimum(d,H+1),minlength=H+2)[:H+1]/len(d)
    tails=[np.ones(H+1)]
    for _ in range(H):
        tails.append(np.cumsum(p))
        p=np.convolve(p,step)[:H+1]
    return -np.diff(np.array(tails+[np.zeros(H+1)]),axis=0).T

class Translator:
    def __init__(self,bank):
        self.reader=Clock(bank);self.d=deque(maxlen=24)
    def step(self,x):
        a=self.reader;n=a.n;first=a.step(x)
        if a.n==1 and n:self.d.append(n)
        w=np.zeros((8,8))
        if len(a.past)>=2:
            u=np.stack([a.past[-2],a.past[-1],a.avg])
            w=a.bank[(((u[:-1]@a.bank)-u[1:])**2).sum((1,2)).argmin()]
        out=[a.avg.copy(),first]
        for _ in range(10):out.append(out[-1]@w)
        return np.stack(out),counts(list(self.d),a.n)

class Delayed:
    def __init__(self,h):
        self.h=h;self.q=deque(maxlen=h+8);self.hist=deque(maxlen=64)
        self.inv=np.eye(64);self.w=np.zeros((64,8))
    def step(self,x,out):
        self.q.append((x,out))
        if len(self.q)>self.h:
            f=self.q[-1-self.h][1];self.hist.append((f@f.T,f@x))
        if len(self.q)==self.h+8:
            a=np.stack([v for v,_ in list(self.q)[:8]]).ravel()
            z=self.inv@a;k=z/(1+a@z)
            self.w+=np.outer(k,x-a@self.w)
            self.inv-=np.outer(k,z)
        coef=np.linalg.solve(np.eye(12)+sum(f for f,_ in self.hist),sum((v for _,v in self.hist),np.zeros(12)))
        raw=np.stack([v for v,_ in list(self.q)[-8:]]).ravel()
        return coef@out,raw@self.w if len(raw)==64 else np.zeros(8)
