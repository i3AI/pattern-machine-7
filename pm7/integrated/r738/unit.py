import numpy as np
from collections import deque
from copy import deepcopy
from pm7.integrated.r736.unit import Moments
def fit(m):
    _,d,path,_=m.fit()
    return path(d(slice(None)))
class Learn:
    def __init__(self,j,m):
        self.j=j;self.m=deepcopy(m);self.old=fit(m);self.tmp=None
        self.queue=deque(maxlen=40);self.recent=deque(maxlen=384);self.err=deque(maxlen=96)
    def update_fit(self):
        if self.j==3:self.tmp=fit(self.m)
        if self.j in (0,2,4) and len(self.recent)>=48:
            x,y=map(np.stack,zip(*self.recent))
            m=Moments(18);m.n=len(x);m.a=x.sum(0);m.b=y.sum(0);m.g=x.T@x;m.c=x.T@y
            self.tmp=fit(m)
    def select(self,changed=False):
        if self.tmp is None:return False
        if self.j==0:return sum(self.err)>0
        return changed if self.j==4 else True
    def issue(self,t,p,goal,coin,option,changed=False):
        if t%32==0:self.update_fit()
        use=self.select(changed)
        x=p-p.mean(0)
        w=self.tmp if use else self.old
        v=x@(w@goal.ravel()) if self.j!=5 else np.zeros(len(x))
        pick=option if coin or self.j==5 else int(v.argmax())
        pair=None
        if self.j==0 and coin and self.tmp is not None:pair=np.stack([x[pick]@self.old,x[pick]@self.tmp])
        self.pending=p[pick],coin,pair
        return pick,v,use
    def learn(self,y):
        self.queue.append((*self.pending,y))
        if len(self.queue)<40:return
        x,coin,pair,_=self.queue[0]
        if self.j==3 or (coin and self.j in (0,2,4)):
            out=np.concatenate([a[-1] for a in self.queue])
            if pair is not None:
                e=((out-pair)**2).sum(1);self.err.append(e[0]-e[1])
            if self.j==3:self.m.add(x,out)
            else:self.recent.append((x,out))
