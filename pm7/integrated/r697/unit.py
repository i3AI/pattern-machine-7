import numpy as np
class Net:
    def __init__(self,k):
        r=np.random.default_rng([697,k,1])
        self.V=np.repeat(r.normal(0,.1,(1,128,4)),3,0)
        self.mean=np.zeros(128);self.count=np.full(128,2.)
        self.pairs=np.zeros((128,128));self.N=self.pairs.copy()
        self.co=np.zeros((32,32));self.F=self.co.copy()
    def learn(self,z,y,allowed):
        error=y-self.mean[z]
        self.mean*=self.count
        self.count+=np.bincount(z,minlength=128)
        self.mean+=np.bincount(z,y,128);self.mean/=self.count
        left=np.flatnonzero(allowed)*2;right=left+1
        a=z[left];b=z[right];e=error[left]*error[right];t=y[left]*y[right]
        for i,j in [(a,b),(b,a)]:
            np.add.at(self.pairs,(i,j),e);np.add.at(self.N,(i,j),1)
            np.add.at(self.co,(i//4,j//4),e);np.add.at(self.F,(i//4,j//4),1)
        l=np.stack([a,a//4,a]);r=np.stack([b,b//4,b])
        ix=np.arange(3)[:,None]
        A=self.V[ix,l];B=self.V[ix,r]
        g=np.zeros_like(self.V);step=.04*(np.stack([e,t,t])-(A*B).sum(2))
        np.add.at(g,(ix,l),step[:,:,None]*B);np.add.at(g,(ix,r),step[:,:,None]*A)
        self.V+=g/np.maximum(1,np.linalg.norm(g,axis=2,keepdims=True)/.15)
        self.V/=np.maximum(1,np.linalg.norm(self.V,axis=2,keepdims=True))
    def links(self,group,role):
        V=self.V.copy();V[1]=V[1,np.arange(128)//4]
        L=V@V.transpose(0,2,1);same=group[:,None]==group
        R=np.repeat(np.repeat(same,4,0),4,1)
        known=.64*np.outer(role,role)*R
        dense=self.pairs/np.maximum(1,self.N)
        grouped=np.repeat(np.repeat(self.co/np.maximum(1,self.F),4,0),4,1)*R
        return np.stack([L[0],np.zeros_like(dense),np.ones_like(dense),L[1],L[2],dense,L[0],grouped,known])
def predict(mean,links,z,y):
    u=z[:,0];v=z[:,1:];errors=y[:,1:]-mean[v]
    W=links[:,u[:,None],v]
    E=np.broadcast_to(errors,W.shape).copy();E[6]=np.roll(errors,1,0)
    return np.clip(mean[u]+(W*E).sum(2)/np.maximum(1,abs(W).sum(2)),-1,1),W,E
