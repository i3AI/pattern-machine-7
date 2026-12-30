import numpy as np
from collections import deque
from itertools import combinations
from ..r474.time import counts

def fit(stat):
    xx,xy,n=stat
    return np.linalg.solve(xx+.001*np.maximum(n,1)[:,None,None]*np.eye(8),xy.T[...,None])[...,0].T

def cost(xx,delta):
    return np.einsum('ji,ijk,ki->',delta,xx,delta)

def merge(bank):
    best=None
    for i,j in combinations(range(6),2):
        stat=tuple(a+b for a,b in zip(bank[i][0],bank[j][0]))
        w=fit(stat)
        score=sum(cost(bank[k][0][0],w-bank[k][1]) for k in (i,j))
        if best is None or score<best[0]:best=score,i,j,stat,w
    _,i,j,stat,w=best
    bank[i]=(stat,w);del bank[j]

class Learner:
    def __init__(self,ch,name):
        self.name=name
        self.bank=[((np.tile(xx,(8,1,1)),xy,np.full(8,n)),w) for (xx,xy,n),w in ch.bank] if name!='Local' else []
        self.w=np.zeros((8,8));self.c=np.tile(np.eye(8)/8,(8,1,1))
        self.prev=self.anchor=self.pending=None
        self.hist=deque(maxlen=34)
        self.refresh()
    def maps(self):return np.array([w for _,w in self.bank]).reshape(-1,8,8)
    def refresh(self):
        self.props=np.concatenate([[self.w,np.zeros_like(self.w)],self.w@self.maps()])
        self.mat=(51*self.w+self.props[1:].mean(0))/52
        self.guess=np.zeros(8) if self.prev is None else self.prev@self.mat
    def update(self,y,mask):
        x=self.prev
        if x is not None:
            valid=mask if self.name!='Upper' else np.ones(8,bool)
            scale=np.r_[0.,.125,np.full(len(self.bank),.02)]
            z=scale[:,None,None]*np.broadcast_to(x,(len(scale),8,8));z[0]=self.c@x
            v=.04+z@x
            e=y-x@self.props
            score=np.log(np.r_[51.,np.full(len(scale)-1,1/(len(scale)-1))])-.5*((np.log(v)+e*e/v)[:,valid]).sum(1)
            j=score.argmax();q=np.exp(score-score[j])
            if self.name not in ('Frozen','Local') and q[1:].sum()>q[0]:
                self.anchor=self.w
                self.pending=None
                if len(self.hist)==34:
                    a,b,m=map(np.stack,zip(*list(self.hist)[:-2]))
                    self.pending=(np.einsum('ti,tj,tk->ijk',m.astype(float),a,a),a.T@(b*m),m.sum(0))
                self.hist.clear()
            if j:self.c=np.tile(scale[j]*np.eye(8),(8,1,1))
            gain=(valid/v[j])[:,None]*z[j]
            self.w=self.props[j]+(gain*e[j,:,None]).T
            self.c-=gain[:,:,None]*z[j,:,None,:]
            if self.anchor is not None:
                self.hist.append((x@self.anchor,y,mask if self.name!='Lower' else np.ones(8,bool)))
                if len(self.hist)==2 and self.pending is not None:
                    merge(self.bank)
                    self.bank.append((self.pending,fit(self.pending)))
                    self.pending=None
        self.prev=y;self.refresh()

class Reader:
    def __init__(self,ch,names):
        self.models=[Learner(ch,k) for k in names]
        self.n=0;self.done=deque(maxlen=24)
        self.old=None
    def step(self,x):
        ok=np.isfinite(x)
        if self.n:
            use=ok&(self.k>0)
            change=np.sum((self.avg[use]-x[use])**2/(.04*(1+1/self.k[use])))>24
        if not self.n or change:
            if self.n:
                self.done.append(self.n)
                for model in self.models:model.update(np.where(self.k, self.avg,model.guess),self.k>0)
            self.k=np.zeros(8,int);self.avg=np.zeros(8);self.n=0
        self.k+=ok;self.n+=1
        self.avg[ok]+=(x[ok]-self.avg[ok])/self.k[ok]
    def forecast(self,known=None):
        w=[m.mat for m in self.models]
        states=[np.where(self.k,self.avg,m.guess) for m in self.models]
        if known is not None:
            w.append(known)
            states.append(np.where(self.k,self.avg,self.old@known if self.old is not None else 0))
        out=[np.stack(states)];w=np.stack(w)
        for _ in range(11):out.append(np.einsum('ij,ijk->ik',out[-1],w))
        p=counts(list(self.done),self.n)[[2,6,11]]
        return np.concatenate([np.einsum('hn,nmk->hmk',p,out),out[1][None],out[0][None]])
