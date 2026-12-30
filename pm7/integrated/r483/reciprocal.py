import numpy as np

# Each row is an independent stream. All residuals used for learning are observed.
def apply(w,x):return np.einsum('bij,bj->bi',w,x)
class Correction:
    def __init__(self,n):
        self.C=np.tile(np.eye(8),(n,1,1));self.row=np.arange(n)[:,None,None]
    def revise(self,prior,x,vis):
        e=np.where(np.isfinite(x),x-prior,0.)
        col=vis[:,None,:];row=vis[:,:,None]
        z=np.linalg.solve(self.C[self.row,row,col]+.05*np.eye(6),np.take_along_axis(e,vis,axis=1)[...,None])
        corrected=prior+(self.C[self.row,np.arange(8)[None,:,None],col]@z)[...,0]
        self.C=.98*self.C+.02*e[:,:,None]*e[:,None,:]
        return np.where(np.isfinite(x),x,corrected)

class Unit(Correction):
    def __init__(self,n,lags=1):
        super().__init__(n)
        width=1+8*lags
        self.H=np.zeros((n,width));self.H[:,0]=1
        self.W=np.zeros((n,8,width));self.P=np.tile(np.eye(width),(n,8,1,1))
    def predict(self):return apply(self.W,self.H)
    def finish(self,prior,x,vis):
        belief=self.revise(prior,x,vis)
        z=np.einsum('boij,bj->boi',self.P,self.H)
        gain=z/(1+np.einsum('boi,bi->bo',z,self.H))[:,:,None]
        gain[~np.isfinite(x)]=0
        error=np.where(np.isfinite(x),x-self.predict(),0.)
        self.W+=gain*error[:,:,None]
        self.P-=gain[:,:,:,None]*z[:,:,None,:]
        self.H[:,9:]=self.H[:,1:-8].copy()
        self.H[:,1:9]=belief
        return belief

class Mixer:
    def __init__(self,n):
        self.a=np.ones((n,8));self.b=self.a.copy();self.c=np.zeros_like(self.a)
    def predict(self,fast,slow):
        self.weight=np.clip((self.a-self.c)/np.maximum(self.a+self.b-2*self.c,1e-12),0,1)
        return fast+self.weight*(slow-fast)
    def observe(self,x,fast,slow):
        f=x-fast;s=x-slow
        for a,v in [(self.a,f*f),(self.b,s*s),(self.c,f*s)]:
            a+=np.where(np.isfinite(x),.02*(v-a),0.)

def stream(x,checkpoint=None):
    n=len(x);fast=Unit(n);flat=Unit(n,4);slow=Unit(n)
    pair=Unit(n);delay=Unit(n);late=Correction(n);current=Correction(n)
    mixers=[Mixer(n) for _ in range(3)]
    total=np.zeros((n,8));counts=total.copy();last=total.copy();queue=[total.copy() for _ in range(16)]
    for i,v in enumerate(x.transpose(1,0,2)):
        if i%4==0:
            advance=slow.predict();past=queue.pop(0);queue.append(advance)
            vis=np.where(np.isfinite(v))[1].reshape(n,6)
        mean=total/np.maximum(1,counts)
        p,f,d,b=pair.predict(),fast.predict(),delay.predict(),flat.predict()
        inputs=[(p,advance),(d,past),(f,advance)]
        joint,old,output=[m.predict(*a) for m,a in zip(mixers,inputs)]
        prior=np.stack([joint,f,old,output,b,mean,last],1)
        after=np.stack([pair.finish(joint,v,vis),fast.finish(f,v,vis),delay.finish(old,v,vis),late.revise(output,v,vis),flat.finish(b,v,vis),current.revise(mean,v,vis),np.where(np.isfinite(v),v,last)],1)
        if checkpoint is not None:checkpoint(i,prior,after,advance,p,mixers[0].weight)
        for m,a in zip(mixers,inputs):m.observe(v,*a)
        if i%4==3:slow.finish(advance,x[:,i-3:i+1].mean(1),vis)
        last=after[:,-1];total+=np.nan_to_num(v);counts+=np.isfinite(v)
        yield prior,after
