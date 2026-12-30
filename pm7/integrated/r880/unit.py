import numpy as np

class Region:
    def __init__(self,width,models,bias):
        self.g=0;self.h=0;self.queue=[];self.bias=bias
        self.w=np.zeros((models,4,width,3));self.b=np.full((models,4,3),bias)
    def read(self,a):
        return (a[...,None,:]@self.w)[...,0,:]+self.b
    def learn(self,q,label,m):
        # tick, model, group, channel
        a=np.concatenate([q,np.ones((*q.shape[:-1],1))],-1).transpose(1,2,0,3)
        mask=m.transpose(1,2,0)
        g=(a.swapaxes(-1,-2)[:,:,None]*mask[None,:,:,None,:])@a[:,:,None]
        h=(label.transpose(1,2,3,0)*mask[None])@a
        self.queue.append((g,h))
        self.g=self.g+g;self.h=self.h+h
        if len(self.queue)>16:
            u,v=self.queue.pop(0)
            self.g-=u;self.h-=v
        count=self.g[..., -1,-1:]
        n=np.maximum(count,1)
        mu=self.g[..., -1,:-1]/n
        avg=self.h[..., -1:]/n
        c=self.g[..., :-1,:-1]/n[...,None]-mu[...,None]*mu[...,None,:]
        w=np.linalg.solve(c+.01*np.eye(a.shape[-1]-1),(self.h[..., :-1]/n-avg*mu)[...,None])[...,0]
        self.w=w.swapaxes(-1,-2)
        self.b=np.where(count[...,0]>0,avg[...,0]-(w*mu).sum(-1),self.bias)
def online(x,m):
    n=len(x);x=x.reshape(n,4,3);m=m.reshape(n,4,3)
    peer=np.stack([np.where(np.arange(12)//3!=j)[0] for j in range(4)])
    lower=Region(3,3,.5);upper=Region(9,3,0.);flat=Region(21,1,.5)
    state=np.full((3,4,3),.5);d=np.full((4,3),.5)
    prior=np.empty((n,4,4,3));post=np.empty_like(prior)
    y=np.where(m,x,0)
    a=np.empty((64,3,4,3));q=np.empty((64,3,4,9));b=np.zeros((64,1,4,21))
    for start in range(0,n,64):
        for i in range(64):
            t=start+i
            a[i]=state-.5
            p=prior[t];z=post[t]
            p[:3]=np.clip(lower.read(a[i]),0,1)
            b[i,0,:,:12]=d.ravel()-.5;b[i,0,:,12:]=0.
            p[3]=np.clip(flat.read(b[i])[0],0,1)
            obs=y[t]-.5*m[t]
            q[i,:2]=(y[t]-p[:2]*m[t]).reshape(2,12)[:,peer]
            q[i,2]=obs.ravel()[peer]
            b[i,0,:,12:]=q[i,2]
            z[:3]=np.clip(p[:3]+upper.read(q[i]),0,1)
            z[3]=np.clip(flat.read(b[i])[0],0,1)
            state=np.where(m[t],y[t],z[:3])
            state[1]=np.where(m[t],y[t],p[1])
            d=np.where(m[t],y[t],z[3])
        s=slice(start,start+64)
        lower.learn(a,y[s,None],m[s])
        upper.learn(q,y[s,None]-prior[s,:3],m[s])
        flat.learn(b,y[s,None],m[s])
    return dict(prior=prior.reshape(n,4,12),post=post.reshape(n,4,12))

