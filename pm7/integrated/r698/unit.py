import numpy as np

class Net:
    def __init__(self,k,mate):
        self.V=np.random.default_rng([698,k,1]).normal(0,.1,(4,128,4))
        self.V[1:]=self.V[0]
        self.mean=np.zeros(128);self.count=np.full(128,2.)
        self.errors=np.ones((3,32));self.available=1;self.mate=mate
    def issue(self,z,y,group,role):
        u=z[:,0];v=z[:,1:];idx=u//4
        local=self.mean[u]
        w=np.einsum('mni,mnki->mnk',self.V[:,u],self.V[:,v])
        links=.64*role[u,None]*role[v]*(group[idx,None]==group[v//4])
        w=np.concatenate([w,links[None]])
        p=np.clip(local+(w*(y[:,1:]-self.mean[v])).sum(2)/np.maximum(1,abs(w).sum(2)),-1,1)
        a=self.available;ix=np.arange(len(z));choice=self.errors[:a].argmin(0)
        joint=self.errors[:a].mean(1).argmin()
        out=np.stack([p[choice[idx],ix],p[0],p[joint],p[choice[(idx+1)%32],ix],p[:a].mean(0),p[3 if a>1 else 0],local,p[4]])
        return out,w,p,choice,int(joint)
    def learn(self,z,y,t):
        e=y-self.mean[z];u=z//4
        V=self.V[:self.available,z]
        W=V@V.swapaxes(-2,-1)
        W*=(u[:,:,None]!=u[:,None,:])&(self.mate[u][:,:,None]!=u[:,None,:])
        loss=(e-(W*e[:,None,:]).sum(3)/np.maximum(1,abs(W).sum(3)))**2
        count=np.bincount(u.ravel(),minlength=32);mask=count>0
        for a,h in enumerate(loss):
            l=np.bincount(u.ravel(),h.ravel(),32)
            self.errors[a,mask]+=.15*(l[mask]/count[mask]-self.errors[a,mask])
        self.mean*=self.count
        self.count+=np.bincount(z.ravel(),minlength=128)
        self.mean+=np.bincount(z.ravel(),y.ravel(),128);self.mean/=self.count
        a=z.ravel()[::2];b=z.ravel()[1::2]
        err=e.ravel()[::2]*e.ravel()[1::2]-(self.V[0,a]*self.V[0,b]).sum(1)
        err*=self.mate[a//4]!=b//4
        g=np.zeros_like(self.V[0])
        for i,j in [(a,b),(b,a)]:np.add.at(g,i,.04*err[:,None]*self.V[0,j])
        self.V[0]+=g/np.maximum(1,np.linalg.norm(g,axis=1,keepdims=True)/.15)
        self.V[0]/=np.maximum(1,np.linalg.norm(self.V[0],axis=1,keepdims=True))
        if (t+1)%800==0:
            slot=1+(t//800)%2
            if self.available==1:self.V[3]=self.V[0]
            self.available=min(self.available+1,3)
            self.V[slot]=self.V[0];self.errors[slot]=self.errors[0]

