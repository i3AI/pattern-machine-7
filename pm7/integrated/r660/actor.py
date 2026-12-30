import numpy as np
from pm7.integrated.r659.driver import tag
from pm7.integrated.r657.relay import View,Edge,rows
from pm7.integrated.r656.link import tags
class Actor:
    def __init__(self,policy):
        self.policy=policy;self.sensors=[View() for _ in range(3)]
        self.edges=[Edge(),Edge(),Edge()]
        self.buffer=np.zeros((192,10));self.n=0
        self.q=np.zeros((3,14,4));self.seen=np.zeros(3,int)
        self.mean=np.zeros((2,4));self.count=np.zeros(2)
    def fit(self):
        x=self.buffer[:,1:6];y=self.buffer[:,6:]
        g=x[None]*(self.buffer[None,:,0]==np.arange(1,4)[:,None])[:,:,None]
        self.motor=np.linalg.solve(g.transpose(0,2,1)@g+np.eye(5),g.transpose(0,2,1)@y)
        a=5 if self.policy==2 else 25
        self.W=[e.weights(a)[:,:a] for e in self.edges]
    def choose(self,x,goal):
        y=np.r_[1,x]@self.motor
        mx=np.column_stack([np.ones(3),y])
        if self.policy!=2:
            mx=(np.r_[1,tags[self.sensors[0].m.i]][None,:,None]*mx[:,None,:]).reshape(3,25)
        b=mx@self.W[0]
        pred=(mx@self.W[2] if self.policy==3 else b@self.W[1])[:,1:5]
        return ((pred-goal)**2).mean(1).argmin(),pred,y,b
    def learn(self,t,x,a,obs,edge):
        if 0 in obs and not (self.policy==1 and edge<0):
            self.buffer[self.n%192]=np.r_[a+1,1,x,obs[0]]
            self.n+=1
        result=None
        if edge>=0:
            e=edge
            l=tag(obs[e],self.sensors[e].m.i);h=tag(obs[e+1],self.sensors[e+1].m.i)
            if self.policy==0:
                pred=l@self.W[e][:,1:5]
                avg=self.mean[e]/max(1,self.count[e])
                result=np.r_[((pred-obs[e+1])**2).mean(),((avg-obs[e+1])**2).mean(),1]
                self.mean[e]+=obs[e+1];self.count[e]+=1
            self.edges[e].add(l[None],h[None])
            if self.policy==3 and e==0:self.edges[2].add(l[None],tag(obs[2],0)[None])
        for d in range(3):
            if d not in obs or (self.policy==3 and edge==0 and d==2):
                self.seen[d]=0;continue
            self.q[d,:-1]=self.q[d,1:].copy();self.q[d,-1]=obs[d]
            self.seen[d]+=1
            if t%10==3 and self.seen[d]>=14:self.sensors[d].learn(*rows(self.q[d],4))
        return result

