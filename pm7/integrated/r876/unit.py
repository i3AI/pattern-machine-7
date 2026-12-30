import numpy as np

class Unit:
    def __init__(self):
        self.g=0;self.h=0;self.queue=[]
        self.w=np.zeros((3,12,24));self.bias=np.full((3,12),.5)
    def predict(self,a):
        return np.clip((self.w@a[:,:,None])[:,:,0]+self.bias,0,1)
    def observe(self,a,y,seen):
        u=np.concatenate([a,np.ones((*a.shape[:2],1))],2)
        g=(u.transpose(0,2,1)[:,None]*seen.T[None,:,None])@u[:,None]
        h=(y*seen).T@u
        self.queue.append((g,h))
        self.g=self.g+g;self.h=self.h+h
        if len(self.queue)>16:
            v,b=self.queue.pop(0)
            self.g-=v;self.h-=b
        count=self.g[:,:,-1,-1:]
        n=np.maximum(count,1)
        mu=self.g[:,:,-1,:24]/n
        avg=self.h[:,:,-1:]/n
        c=self.g[:,:,:24,:24]/n[...,None]-mu[...,None]*mu[:,:,None]
        self.w=np.linalg.solve(c+.01*np.eye(24),(self.h[:,:,:24]/n-avg*mu)[...,None])[...,0]
        self.bias=np.where(count[:,:,0]>0,avg[:,:,0]-(self.w*mu).sum(2),.5)
def online(x,m):
    n=len(x)
    fast=Unit();slow=Unit()
    a=np.zeros((3,24));b=a.copy();ema=np.full(12,.5)
    f=np.empty((n,5,12));p=np.empty_like(f);s=np.empty((n//8,5,12))
    y=np.where(m,x,0.)
    weights=[];w=np.zeros((5,1))
    for start in range(0,n,64):
        fa=np.empty((3,64,24));sa=np.empty((3,8,24))
        weights.append(w)
        for k in range(8):
            i=start+8*k
            sa[:,k]=b
            h=s[i//8];h[:3]=slow.predict(b);h[4]=ema
            b=np.zeros_like(b)
            for j in range(i,i+8):
                fa[:,j-start]=a
                f[j,:3]=fast.predict(a);f[j,3:]=f[j,2]
                if j==i:h[3]=f[j,2]
                p[j]=f[j]+w*(h-f[j])
                ema+=.1*(y[j]-m[j]*ema)
                a[:,:12]=y[j]-.5*m[j]
                a[0,12:]=(p[j,0]-.5)*(~m[j])
                a[1,:12]+=(p[j,1]-.5)*(~m[j])
                b+=a/8
        z=slice(start,start+64);mask=m[z]
        fast.observe(fa,y[z],mask)
        count=mask.reshape(8,8,12).sum(1)
        slow.observe(sa,y[z].reshape(8,8,12).sum(1)/np.maximum(1,count),count>0)
        delta=(s[start//8:start//8+8].repeat(8,0)-f[z])*mask[:,None]
        w=np.clip((delta*(y[z,None]-f[z])).sum((0,2))/((delta**2).sum((0,2))+1e-9),0,1)[:,None]
        w[3]=0
    return dict(p=p,s=s,f=f,w=np.stack(weights))

