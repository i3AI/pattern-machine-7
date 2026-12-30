import numpy as np
from pm7.integrated.r641.correct import Ties,sufficient,solve,posterior

class Array:
    def __init__(self,refs):
        self.links=Ties(256,refs);self.F=np.zeros((2,32,4,4))
        self.stat=np.zeros((2,32,4,8));self.mass=np.zeros(2)
        self.p=np.zeros((32,4));self.hist=[];self.previous=self.p.copy()
    def sense(self,x,I,y):
        mask,i,ok=self.links.routing()
        S=mask[:,I].astype(float)@sufficient(x[I],y)
        fresh=posterior(S,np.zeros_like(self.p),.25)[0]
        cont=posterior(S,self.p,.0025)[0]
        return .9*cont+.1*fresh,fresh
    def predict(self,states,Q):
        _,idx,ok=self.links.routing()
        future=(states[None,:,:,None,:]@self.F[:,None])[:,:,:,0,:]
        allz=np.concatenate([states[None],future])
        return (allz[:,:,idx]*Q[:,None]).sum(-1)*ok,allz
    def learn(self,x,y,current,nextp):
        mask,_,_=self.links.routing()
        z=solve(mask.astype(float)@sufficient(x,y))
        for j,h in enumerate([1,8]):
            if len(self.hist)<h:continue
            prev=self.hist[-h]
            self.stat[j]*=191/192;self.mass[j]=self.mass[j]*191/192+1
            self.stat[j]+=prev[:,:,None]*np.column_stack([prev,z])[:,None,:]
            self.F[j]=np.linalg.solve(self.stat[j,:,:,:4]+.002*self.mass[j]*np.eye(4),self.stat[j,:,:,4:])
        self.links.update(x,y)
        self.hist=(self.hist+[z])[-8:]
        self.previous=current;self.p=nextp.copy()
        return z
    def absent(self):
        self.hist=[];self.previous=np.zeros_like(self.p)
        self.p=(self.p[:,None]@self.F[0])[:,0]

class Bridge:
    def __init__(self):
        self.C=np.zeros((256,256));self.mass=0
    def add(self,z):
        v=np.array(z).ravel()
        self.C*=191/192;self.C+=np.outer(v,v);self.mass=self.mass*191/192+1
    def read(self,dest):
        src=slice(128*(1-dest),128*(2-dest));dst=slice(128*dest,128*(dest+1))
        G=self.C[src,src]+.002*self.mass*np.eye(128);H=self.C[src,dst]
        dense=np.linalg.solve(G,H)
        grams=G.reshape(32,4,32,4)[np.arange(32),:,np.arange(32),:]
        U=np.linalg.solve(grams,H.reshape(32,4,128))
        score=(U*H.reshape(32,4,128)).reshape(32,4,32,4).sum((1,3))
        ids=score.argmax(0)
        return ids,U.reshape(32,4,32,4)[ids,:,np.arange(32),:],dense

def transfer(bridge,now,previous,fresh,local,aligned):
    ids,T,D=bridge
    def apply(v):return (v[:,None,:]@T)[:,0]
    return np.stack([apply(now[ids]),local,np.zeros_like(local),apply(now[(ids+1)%32]),apply(previous[ids]),
                     (now.ravel()@D).reshape(32,4),aligned,apply(fresh[ids])])
