import numpy as np
from pm7.integrated.r657.relay import View,rows,tags
def tag(x,i):
    return np.outer(np.r_[1,tags[i]],np.r_[1,x]).flatten()

class Driver:
    def __init__(self):
        self.view=[View(),View()]
        self.buf=np.zeros((6,192,13))
        self.count=np.zeros(6,int)
        self.pair=np.zeros((3,25,29))
        self.W=np.zeros((6,3,5,8));self.T=np.zeros((3,25,4))
        self.q=np.zeros((2,14,4))
    def solve(self):
        a=self.buf[:,:,0];x=self.buf[:,:,1:5];y=self.buf[:,:,5:]
        X=np.column_stack([np.ones(6*192),x.reshape(-1,4)]).reshape(6,192,5)
        G=X[:,None]*((a[:,None]==np.arange(1,4)[None,:,None])[:,:,:,None])
        self.W=np.linalg.solve(G.swapaxes(-1,-2)@G+np.eye(5),G.swapaxes(-1,-2)@y[:,None])
        self.T=np.linalg.solve(self.pair[:,:,:25]+np.eye(25),self.pair[:,:,25:])
    def issue(self,x,goal,random,explore):
        z=np.column_stack([np.ones(6),x])
        raw=np.einsum('si,saio->sao',z,self.W)
        p=raw[:,:,4:].copy()
        for j in [0,1]:
            proj=np.einsum('i,ijk->jk',np.r_[1,tags[self.view[j].m.i]],self.T[j].reshape(5,5,4))
            p[j]=proj[0]+raw[j,:,:4]@proj[1:]
        p[3]=self.T[2,0]+raw[3,:,:4]@self.T[2,1:5]
        action=((p-goal)**2).sum(-1).argmin(1)
        action[4]=random
        if explore:action[:]=random
        return action,p,raw
    def learn(self,x,a,y,b,hidden,t):
        ok=np.array([1,not hidden,not hidden,1,0,1],bool)
        k=np.where(ok)[0]
        self.buf[k,self.count[k]%192]=np.column_stack([a[k]+1,x[k],y[k],b[k]])
        self.count[k]+=1
        if not hidden:
            for l,j in enumerate([0,1,3]):
                z=tag(y[j],self.view[j].m.i) if j!=3 else np.r_[1,y[j],np.zeros(20)]
                self.pair[l]+=np.outer(z,np.r_[z,b[j]])
        self.q[:,:-1]=self.q[:,1:].copy();self.q[:,-1]=y[:2]
        if t%10==3 and t>=13:
            for j,v in enumerate(self.view):
                X,Y=rows(self.q[j],4)
                if j==0:
                    gap=v.read(X)[0]
                    result=np.stack([((gap-Y)**2).mean(),((v.total/max(v.count,1)-Y)**2).mean()])
                v.learn(X,Y)
            return result

