from collections import deque
import numpy as np
from ..r462.recall import fit,merge

class Store:
    def __init__(self,source):
        self.bank=list(source.bank)
        self.life=source.life
        self.pending=deque((s,w,list(m)) for s,w,m in source.pending)
        self.age=source.age
        self.recent=source.recent
        self.pairs=deque(zip(list(source.hist)[:-1],list(source.hist)[1:]),maxlen=32)
        self.zero=np.zeros((8,8))
        self.errors={}

    def stored(self):
        return [w for _,w in self.bank]

    def rank(self,x):
        maps=[self.zero,*self.stored(),self.recent]
        keys=[0,*map(id,self.stored()),-1]
        def cost(key):
            v=self.errors.get(key,[])
            return sum(v) if key==0 or len(v)==2 else np.inf
        i=np.argmin([cost(k) for k in keys])
        return np.stack([x@w for w in maps]),i

    def add(self,x,y):
        loss=lambda w:float(np.mean((x@w-y)**2))
        previous=self.stored()
        self.errors={key:(self.errors.get(key,[])+[loss(w)])[-2:]
            for key,w in [(0,self.zero),(-1,self.recent)]+[(id(w),w) for w in previous]}
        best=min(loss(w) for w in [self.zero,*previous])
        for stat,w,m in self.pending:m.append(best-loss(w))
        event=None
        if self.pending and len(self.pending[0][2])==2:
            stat,w,m=self.pending.popleft()
            if min(m)>=.01:
                merged=merge(self.bank) if len(self.bank)==6 else None
                self.bank.append((stat,w));self.pending.clear();self.age=0
                event=[merged,m]
        if event is None:self.age+=1
        xx,xy,n=self.life
        self.life=xx+np.outer(x,x),xy+np.outer(x,y),n+1
        self.pairs.append((x,y))
        u,v=map(np.stack,zip(*self.pairs))
        stat=u.T@u,u.T@v,len(u)
        self.recent=fit(stat)
        if len(u)==32 and self.age>=16:self.pending.append((stat,self.recent,[]))
        self.errors={k:v for k,v in self.errors.items() if k in {0,-1,*map(id,self.stored())}}
        return event
