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
class Net:
    def __init__(self,k):
        r=np.random.default_rng([682,k,1])
        self.S=np.repeat(r.normal(size=(1,8,8)),5,0)
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        self.W=np.zeros((5,8,4,2));self.W[:,:,:2]=r.normal(0,.05,(1,8,2,2))
        self.W[[0,3,4],:,2:]=r.normal(0,.05,(1,8,2,2))
        self.bias=np.zeros((5,8,2))
        self.a=np.full((5,8),.15);self.b=np.full((4,8),.08)
        self.h=np.zeros_like(self.S);self.d=self.h.copy()
        self.u=np.zeros_like(self.b);self.v=self.u.copy()
    def clear(self):
        for val in (self.h,self.d,self.u,self.v):val.fill(0)
    def issue(self,x):
        h,d=trace(x[:,None],self.h,self.d,self.a[:,:,None])
        self.h=h[-1].copy();self.d=d[-1].copy()
        z=np.einsum('tmnd,mnd->tmn',h,self.S)
        raw=np.einsum('tnd,nd->tn',x,self.S[3])
        u,v=trace(np.stack([z[:,0],z[:,2],raw,z[:,4]],1),self.u,self.v,self.b)
        self.u=u[-1].copy();self.v=v[-1].copy()
        out=np.zeros((len(x),5,8,4));out[:,:,:,0]=z;out[:,2,:,0]=.3*u[:,1]
        out[:,0,:,2]=.3*u[:,0];out[:,3,:,2]=u[:,2];out[:,4,:,2]=.3*u[:,3]
        out[:,:,:,1::2]=np.roll(out[:,:,:,::2],-1,2)
        p=np.einsum('tmni,mnij->tmnj',out,self.W)+self.bias
        return x,h,d,z,u,v,out,p
    def learn(self,V,target,sign):
        x,h,d,z,u,v,out,p=[a[:128] for a in V];e=target[:,None]-p
        # Loss reduction divided by the signed perturbation, for each edge separately.
        def credit(slot,noise):
            w=self.W[:,:,slot]
            s=noise[:,None]
            if slot%2:s=np.roll(s,-1,2)
            g=np.einsum('tmnj,mnj->tmn',e,w)-.05*s*(w*w).sum(2)
            return np.roll(g,1,2) if slot%2 else g
        first=(credit(0,sign[:,:,0])+credit(1,sign[:,:,0]))/np.sqrt(2)
        extra=(credit(2,sign[:,:,1])+credit(3,sign[:,:,1]))/np.sqrt(2)
        g=first.copy();g[:,2]=0;g[:,4]=0
        rel=np.stack([.3*extra[:,0],.3*first[:,2],extra[:,3]],1)
        back=np.zeros_like(self.b[:3]);raw=np.zeros_like(first[:,0])
        for t in range(127,-1,-1):
            back=rel[t]+(1-self.b[:3])*back
            more=back*np.sqrt(self.b[:3]*(2-self.b[:3]))
            g[t,0]+=more[0];g[t,2]+=more[1];raw[t]=more[2]
        self.b[:3]=change(self.b[:3],np.mean(rel*v[:,:3],0))
        self.bias+=.04*e.mean(0)
        self.a=change(self.a,np.mean(np.einsum('tmnd,mnd->tmn',d,self.S)*g,0))
        grad=np.einsum('tmnd,tmn->mnd',h,g);grad[3]+=np.einsum('tnd,tn->nd',x,raw)
        update(self.S,grad/128,2)
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        update(self.W,np.einsum('tmni,tmnj->mnij',out,e)/128,(2,3))
