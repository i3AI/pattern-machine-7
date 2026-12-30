import numpy as np
from pm7.integrated.r710.unit import Unit,features,Fit
def align(m,old):
    if not m.any():return old
    v=np.linalg.eigh(m)[1][:,-2:]
    u,_,r=np.linalg.svd(v.T@old)
    return v@u@r
class Net:
    def __init__(self,k):
        self.unit=Unit(2,False)
        q=np.linalg.qr(np.random.default_rng([713,k]).normal(size=(8,2)))[0]
        self.frames=[q.copy() for _ in range(6)]+[np.eye(8),np.empty((8,0))]
        self.readers=[[Fit(9+m.shape[1],8) for m in self.frames] for _ in range(2)]
        self.cross=np.zeros((3,8,8))
        self.moment=np.zeros((9,9))
    def issue(self,h):
        z=self.unit.step(h)[1]
        x=[features(h,z@w) for w in self.frames]
        p=np.array([[a@b.w for a,b in zip(x,r)] for r in self.readers]).transpose(2,0,1,3)
        return z,x,p
    def learn(self,h,y,offer,new):
        z,x,p=offer
        tr=slice(8,27)
        for j in range(1+int(new)):
            for a,b in zip(x,self.readers[j]):b.update(a[tr],y[tr,j])
        e=y[tr]-p[tr,:,-1]
        self.cross*=.95
        self.cross[0]+=z[tr].T@e[:,0]
        if new:
            self.cross[1]+=z[tr].T@e[:,1]
            self.cross[2]+=z[tr].T@np.roll(e[:,1],9,axis=0)
        a=features(z[tr])
        self.moment=.95*self.moment+a.T@a
        m=self.moment
        cov=m[1:,1:]-np.outer(m[0,1:],m[0,1:])/m[0,0]
        l,f,w=self.cross@self.cross.transpose(0,2,1)
        for j,v in enumerate([l+f,l,f if new else l,l+w,cov]):
            self.frames[j]=align(v,self.frames[j])
