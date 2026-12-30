import numpy as np
from pm7.integrated.r743.unit import maps,moments,windows,inputs,views
class Learner:
    def __init__(self,name):
        self.name=name;self.m=np.zeros((2,2,2,57,57))
    def plan(self,t,q,h,rand,coin):
        self.w=np.empty((2,2,2,49,8));gain=np.empty((2,2,2))
        for i in np.ndindex(2,2,2):self.w[i],gain[i]=maps(self.m[i],False)
        diff=gain[h,1,q]-gain[h,0,q]
        due=np.zeros(256)
        if self.name in ('Timely','Stale'):
            dest=np.arange(256)+1+3*h+7*(self.name=='Stale')
            j=dest<256
            np.add.at(due,dest[j],abs(diff[j])*(2*q[j]-1))
        if t<8 or self.name=='Random':a=rand
        elif self.name=='Cycle':a=np.arange(256)//2%2
        else:
            a=(diff+due>0).astype(int)
            if self.name=='Explore':a=np.where(coin<.25,rand,a)
        return a,diff,due
    def predict(self,mean,view,act,q,h):
        u=inputs(mean,view)[:248];j=np.arange(4,252)
        return np.einsum('ni,nij->nj',u,self.w[h[j],act[j],q[j]])
    def learn(self,mean,view,act):
        history=windows(mean,np.arange(248))
        for l,a,b in np.ndindex(2,2,2):
            j=np.arange(4,252);dest=j+1+3*l
            use=(act[j]==a)&(act[dest]==b)
            self.m[l,a,b]+=moments(history[use],mean[j[use]],view[j[use]],view[dest[use]])

