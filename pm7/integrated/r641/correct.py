import numpy as np
from pm7.integrated.r639.anchors import Ties,sufficient,solve

def posterior(S,mu,var):
    # The omitted likelihood constant is common to the two hypotheses.
    G=S[:,:16].reshape(-1,4,4);h=S[:,16:20]
    B=np.eye(4)+G*(var/.01)
    delta=np.linalg.solve(B,((h-(G@mu[...,None])[...,0])*(var/.01))[...,None])[...,0]
    z=mu+delta
    loglike=.5*((np.sum(z*(h-(G@mu[...,None])[...,0]),axis=-1)+
                 np.sum(mu*h,axis=-1))/.01-np.linalg.slogdet(B)[1])
    return z,loglike

def infer(S,p,q):
    fresh,f=posterior(S,np.zeros_like(p),.25)
    cont,c=posterior(S,p,.0025)
    prob=1/(1+np.exp(np.clip(f-c+np.log((1-q)/q),-60,60)))
    return fresh,cont,prob,prob[...,None]*cont+(1-prob[...,None])*fresh

class Correct:
    def __init__(self,n,refs):
        self.ties=Ties(n,refs);m=len(refs)
        self.hist=[];self.stat=np.zeros((2,2,m,4,8));self.mass=np.zeros(2)
        self.F=np.zeros((2,2,m,4,4));self.p=np.zeros((3,m,4));self.odds=np.full((3,m),.9)
    def issue(self,x,I,y):
        mask,i,ok=self.ties.routing()
        S=mask[:,I].astype(float)@sufficient(x[I],y)
        a,b,w,z=infer(S,self.p,self.odds)
        p=self.p[0]
        states=np.stack([z[0],a[0],p,(p+a[0])/2,.9*b[0]+.1*a[0],z[1],z[2]])
        return states,w,mask,i,ok
    def forecast(self,states):
        out=(states[None,:,:,None,:]@self.F[:,0,None])[:,:,:,0,:]
        out[:,6]=(states[6,:,None,:]@self.F[:,1])[:,:,0,:]
        return np.concatenate([states[None],out])
    def update(self,x,y,S,states,forecast):
        resp=infer(S,self.p,self.odds)[2]
        self.odds=np.clip(self.odds+(resp-self.odds)/192,.01,.99)
        self.odds[1]=self.odds[0]
        self.p=np.stack([forecast[1,0],self.p[0],forecast[1,6]])
        now=states[[7,6]]
        for j,h in enumerate([1,8]):
            if len(self.hist)<h:continue
            prev=self.hist[-h];self.mass[j]=self.mass[j]*(191/192)+1
            self.stat[j]*=191/192
            self.stat[j]+=prev[...,None]*np.concatenate([prev,now],-1)[...,None,:]
            self.F[j]=np.linalg.solve(self.stat[j,...,:4]+.002*self.mass[j]*np.eye(4),self.stat[j,...,4:])
        self.hist=(self.hist+[now])[-8:]
        self.ties.update(x,y)
