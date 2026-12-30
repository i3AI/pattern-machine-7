from collections import deque
from itertools import combinations
import numpy as np
from ..r445.consolidate import combine

def fit(stat):
    xx,xy,n=stat
    return np.linalg.solve(xx+.001*max(n,1)*np.eye(len(xx)),xy)

def merge(bank):
    best=None
    for i,j in combinations(range(len(bank)),2):
        stat,w=combine(bank[i][0],bank[j][0])
        cost=sum(np.sum((w-bank[k][1])*(bank[k][0][0]@(w-bank[k][1]))) for k in [i,j])
        if best is None or cost<best[0]:best=cost,i,j,stat,w
    cost,i,j,stat,w=best
    bank[i]=(stat,w);del bank[j]
    return [i,j,cost]

class Recall:
    def __init__(self,seed):
        self.zero=np.zeros((8,8))
        self.life=(self.zero,self.zero,0)
        self.bank=[];self.snap=[];self.pending=deque();self.age=0
        self.hist=deque(maxlen=33);self.rng=np.random.default_rng([seed,462])
        self.recent=self.zero

    def stored(self):return [s[1] for s in self.bank]

    def choose(self,maps):
        weights=np.stack([self.zero,*maps])
        h=np.stack(self.hist)[-3:] if self.hist else np.zeros((1,8))
        err=((h[:-1]@weights-h[1:])**2).sum((1,2))
        j=err.argmin()
        return h[-1]@weights[j],j,err

    def predict(self,frozen=None):
        b,i,err=self.choose([*self.stored(),self.recent])
        s,j,_=self.choose([*self.snap,self.recent])
        last=self.hist[-1] if self.hist else np.zeros(8)
        f=self.choose(frozen)[0] if frozen is not None else b
        return np.stack([b,s,last@self.recent,last@fit(self.life),-b,last@self.zero,f]),i,j,err

    def observe(self,z):
        if not self.hist:
            self.hist.append(z);return None
        x=self.hist[-1]
        self.hist.append(z)
        loss=lambda w:np.mean((x@w-z)**2)
        best=min(loss(w) for w in [self.zero,*self.stored()])
        for stat,w,m in self.pending:m.append(best-loss(w))
        event=None
        if self.pending and len(self.pending[0][2])==2:
            stat,w,m=self.pending.popleft()
            if min(m)>=.01:
                merged=merge(self.bank) if len(self.bank)==6 else None
                self.bank.append((stat,w));self.pending.clear();self.age=0
                event=[merged,m,w]
        if event is None:self.age+=1
        xx,xy,n=self.life
        self.life=xx+np.outer(x,x),xy+np.outer(x,z),n+1
        h=np.stack(self.hist)
        stat=h[:-1].T@h[:-1],h[:-1].T@h[1:],len(h)-1
        self.recent=fit(stat)
        if len(h)==33 and self.age>=16:self.pending.append((stat,self.recent,[]))
        if (n+1)%32==0:
            k=(n+1)//32
            if k<=6:self.snap.append(self.recent)
            else:
                j=self.rng.integers(k)
                if j<6:self.snap[j]=self.recent
        return event
