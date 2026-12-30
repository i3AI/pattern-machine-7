import numpy as np
from pm7.integrated.r645.reuse import Reuse,posterior,sufficient

def stats(x,y):
    return np.concatenate([x[...,None]*x[...,None,:],x[...,None]*y[...,None,:]],axis=-1)
def fit(S):
    return np.linalg.solve(S[...,:4]+.002*np.eye(4),S[...,4:])
def risks(X,F):
    diff=(X[:-1,:,None,None,:]@F[None])[...,0,:]-X[1:,:,None,:]
    return np.median((diff**2).sum(-1),axis=0)
def block(X):
    return np.stack([fit(stats(X[:-h],X[h:]).mean(0)) for h in (1,8)])

class Memory:
    def __init__(self):
        self.S=np.zeros((32,6,2,4,8));self.last=np.zeros((32,6),int)
        self.F=np.zeros((32,6,2,4,4));self.history=[];self.t=0
        self.pool=np.zeros((2,4,32,4,8));self.mass=np.zeros((2,4,32))
        self.fits=np.zeros((2,4,32,4,4))
        self.selected=np.full(32,-1);self.laws=[]
    def add(self,x,label,old):
        self.t+=1;self.history=(self.history+[x])[-24:]
        self.laws=(self.laws+[label])[-9:]
        for i,h in enumerate([1,8]):
            if len(old)<h:continue
            a=old[-h]
            if a is None:continue
            sample=stats(a,x)
            ok=np.all(np.array(self.laws[-h-1:])==label,0) if len(self.laws)>h else np.zeros(32,bool)
            use=np.stack([np.ones(32),np.ones(32),ok&(label==0),ok&(label==1)])
            decay=np.array([1,.875,1,1])[:,None]
            self.mass[i]=decay*self.mass[i]+use
            self.pool[i]=decay[...,None,None]*self.pool[i]+use[...,None,None]*sample
            self.fits[i]=fit(self.pool[i]/np.maximum(1,self.mass[i])[...,None,None])
        if len(self.history)==24 and self.t%24==0:
            X=np.array(self.history);err=risks(X,self.F[:,:,0])
            err[self.last==0]=np.inf
            j=np.where(err.min(1)>.20,self.last.argmin(1),err.argmin(1))
            ind=(np.arange(32),j)
            fresh=err.min(1)>.20
            S=np.stack([stats(X[:-h],X[h:]).mean(0) for h in (1,8)],1)
            self.S[ind]=np.where(fresh[:,None,None,None],S,np.where(self.last[ind][:,None,None,None]>0,self.S[ind]+S,S))
            if not hasattr(self,'count'):self.count=np.zeros_like(self.last)
            self.count[ind]=np.where(fresh,1,self.count[ind]+1)
            self.F[ind]=fit(self.S[ind]/self.count[ind][:,None,None,None])
            self.last[ind]=self.t
    def predictors(self,recent,label):
        r=np.arange(32);pool=self.fits[:,0]
        told=self.fits[:,2+label,r]
        X=np.array(self.history)
        options=np.stack([pool,recent,self.fits[:,1]],2)
        chosen=recent;mix=recent
        if len(X)>1:
            risk=risks(X[-9:],self.F[:,:,0]);risk[self.last==0]=np.inf
            newest=self.last.argsort(1)[:,::-1]
            j=newest[r,np.take_along_axis(risk,newest,axis=1).argmin(1)]
            self.selected=np.where(self.last[r,j]>0,j,-1)
            chosen=np.where((self.selected>=0)[None,:,None,None],self.F[r,j].swapaxes(0,1),recent)
            mix=options[:,r,risks(X[-9:],options[0]).argmin(1)]
        refit=block(X) if len(X)>=24 else recent
        return np.stack([chosen,recent,pool,mix,refit,told])

class Recognize(Reuse):
    def __init__(self,refs):
        super().__init__(refs);self.mem=[Memory(),Memory()]
    def issue(self,a,x,J,y,label):
        v=self.correct(a,x,J,y)
        F=self.mem[a].predictors(self.F[a],label)
        p=np.broadcast_to(v[1].reshape(32,4),(6,32,4))
        if self.hist and self.hist[-1][0]==a:
            p=(self.hist[-1][1].reshape(32,1,4)@F[:,0])[:,:,0]
        S=self.ties[a].routing()[0][:,J].astype(float)@sufficient(x[J],y)
        z=.9*posterior(S,p,.0025)[0]+.1*v[2].reshape(32,4)
        out=np.concatenate([z[:,None],(z[:,None,:,None,:]@F)[:,:,:,0,:]],1)
        return np.concatenate([out,np.zeros_like(out[:1])]).transpose(1,0,2,3).reshape(3,7,128)
    def update(self,a,x,y,label):
        old=[v.reshape(32,4) if b==a else None for b,v in self.hist]
        z=self.learn(a,x,y).reshape(32,4)
        m=self.mem[a]
        if not old or old[-1] is None:
            m.history=[];m.laws=[];m.t=24*((m.t+23)//24)
        m.add(z,label,old)
        return z
