import numpy as np

def trace(x,h,d,a):
    b=np.sqrt(a*(2-a));hist=[];diff=[]
    for v in x:
        d=(1-a)*d+a*(1-a)*((1-a)/b*v-h)
        h=(1-a)*h+b*v
        hist.append(h);diff.append(d)
    return np.stack(hist),np.stack(diff)

def change(a,g):
    logit=np.log(a/(1-a))+np.clip(.15*g,-.1,.1)
    return np.clip(1/(1+np.exp(-logit)),.015,.8)
def update(w,g,axes):
    w+=g*np.minimum(.04,.2/np.maximum(1e-12,np.sqrt(np.sum(g*g,axis=axes,keepdims=True))))
def corr(y,lag):
    n=min(128,len(y)-lag)
    x=y[:n];v=y[lag:lag+n]
    x=x-x.mean(0);v=v-v.mean(0)
    a=np.sqrt((x*x).mean(0));b=np.sqrt((v*v).mean(0))
    return np.divide((x*v).mean(0),a*b,out=np.zeros(8),where=(a>=1e-10)&(b>=1e-10))
def classify(centers,val,radius,train):
    dist=[np.mean((val-c)**2)**.5 for c in centers]
    if not dist or (train and len(dist)<2 and min(dist)>radius):
        j=len(dist);centers.append(val.copy())
    else:
        j=int(np.argmin(dist))
        if train:centers[j]+=.1*(val-centers[j])
    return 1-j
class Net:
    def __init__(self,k):
        r=np.random.default_rng([682,k,1])
        self.S=np.repeat(r.normal(size=(1,8,8)),6,0)
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        self.W=np.repeat(r.normal(0,.05,(1,1,8,2,2)),6,0)
        self.W=np.repeat(np.concatenate([self.W,np.broadcast_to(r.normal(0,.05,(1,1,8,2,2)),self.W.shape)],3),2,1)
        self.bias=np.zeros((6,2,8,2))
        self.a=np.full((6,8),.15);self.b=np.full((6,8),.08)
        self.h=np.zeros_like(self.S);self.d=self.h.copy()
        self.u=np.zeros_like(self.b);self.v=self.u.copy()
        self.q=np.array([.5,.5,.5,1.,.5,1.])
        self.rel=[];self.centers=[];self.last=np.zeros((7,8));self.mean=np.zeros(8)
    def issue(self,y,domain):
        x=np.lib.stride_tricks.sliding_window_view(np.vstack([self.last,y]),8,axis=0)
        self.last=y[-7:].copy()
        h,d=trace(x[:,None],self.h,self.d,self.a[:,:,None])
        self.h=h[-1].copy();self.d=d[-1].copy()
        z=np.einsum('tmnd,mnd->tmn',h,self.S)
        u,v=trace(z,self.u,self.v,self.b)
        self.u=u[-1].copy();self.v=v[-1].copy()
        out=np.stack([z,np.roll(z,-1,2),.3*u,.3*np.roll(u,-1,2)],3)
        pred=np.einsum('tmni,manij->tmanj',out[:128],self.W)+self.bias
        self.q[5]=1-domain
        mix=np.stack([self.q,1-self.q],1)
        p=np.einsum('tmanj,ma->tmnj',pred,mix)
        means=[]
        for obs in y:
            self.mean=self.mean+(obs-self.mean)/128;means.append(self.mean)
        return x,h,d,v,out,pred,np.concatenate([p,np.repeat(np.stack(means[:128])[:,None,:,None],2,3)],1),mix
    def observe(self,V,y,sign,train):
        x,h,d,v,out,pred,p,mix=V
        target=np.stack([y[1:129],y[4:132]],2)
        e=target[:,None,None]-pred
        self.feature=np.r_[corr(y,1),corr(y,4)]
        self.q[:2]=classify(self.rel,self.feature,.20,train)
        self.q[4]=classify(self.centers,y.mean(0),.024,train)
        if not train:return
        weights=np.stack([self.q,1-self.q],1)
        def credit(slot):
            w=self.W[:,:,:,slot]
            s=sign[:,None,None,:,slot//2]
            if slot%2:s=np.roll(s,-1,3)
            g=np.einsum('tmanj,manj->tman',e,w)-.05*s*(w*w).sum(3)
            g=np.einsum('tman,ma->tmn',g,weights)
            return np.roll(g,1,2) if slot%2 else g
        g=(credit(0)+credit(1))/np.sqrt(2)
        rel=.3*(credit(2)+credit(3))/np.sqrt(2)
        g[:,1]=0;rel[:,1]=0;back=np.zeros_like(self.b)
        for t in range(127,-1,-1):
            back=rel[t]+(1-self.b)*back
            g[t]+=back*np.sqrt(self.b*(2-self.b))
        self.b=change(self.b,np.mean(rel*v[:128],0))
        self.a=change(self.a,np.mean(np.einsum('tmnd,mnd->tmn',d[:128],self.S)*g,0))
        update(self.S,np.einsum('tmnd,tmn->mnd',h[:128],g)/128,2)
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        e*=weights[:,:,None,None]
        self.bias+=.04*e.mean(0)
        update(self.W,np.einsum('tmni,tmanj->manij',out[:128],e)/128,(3,4))
