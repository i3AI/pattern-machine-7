import numpy as np
def step(W,g,axis):
    W+=g*np.minimum(.04,.2/np.maximum(np.sqrt((g*g).sum(axis,keepdims=True)),1e-12))
class Ring:
    def __init__(self,k,n):
        self.n=n;r=np.random.default_rng([677,k,1])
        s=r.normal(size=(32,24))[:n];s/=np.linalg.norm(s,axis=1,keepdims=True)
        self.S=np.repeat(s[None],6,0)
        self.R=np.repeat(r.normal(size=(32,2,2))[None,:n],6,0)/np.sqrt(2)
    def predict(self,x):
        z=np.einsum('tnd,mnd->mtn',x,self.S)
        v=np.stack([z,np.roll(z,-1,2)],3)
        return v,np.einsum('mtni,mnij->mtnj',v,self.R)
    def learn(self,x,v,p,target,sign):
        e=target[None]-p
        delta=.1*np.stack([sign,np.roll(sign,-1,1)],2)
        change=np.einsum('tni,mnij->mtnj',delta,self.R)
        gain=(change*(e-.5*change)).sum(3)
        near=(gain+np.roll(gain,1,2))/np.sqrt(2)
        global_score=gain.sum(2,keepdims=True)/np.sqrt(self.n)
        g=near.copy();g[1]=global_score[1];g[2]=np.roll(near[2],self.n//2,1)
        g[5]=global_score[5]*np.sqrt(np.mean(near[5]**2)/max(np.mean(global_score[5]**2),1e-12))
        credit=g*sign[None]*10
        ex=np.einsum('tnj,nij->tni',e[3],self.R[3])
        credit[3]=(ex[:,:,0]+np.roll(ex[:,:,1],1,1))/np.sqrt(2);credit[4]=0
        step(self.S,np.einsum('mtn,tnd->mnd',credit,x)/len(x),2)
        self.S/=np.linalg.norm(self.S,axis=2,keepdims=True)
        step(self.R,np.einsum('mtni,mtnj->mnij',v,e)/len(x),(2,3))
