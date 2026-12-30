import numpy as np
from pm7.integrated.r794.unit import Wide,chain

def embed(m,turn,smooth=False):
    n=m.shape[1];eye=np.eye(n);Q=np.ones((n,n))
    for j,l in enumerate(m):
        if j==turn:continue
        I=np.flatnonzero(l>=0)
        if not len(I):continue
        A=eye[l[I]]-eye[I]
        if not smooth:A-=A.mean(0)
        Q+=A.T@A
    return np.linalg.eigh(Q)[1][:,:2]

class Frame:
    def __init__(self,z,m):
        self.z=z;self.x=np.column_stack([z,np.ones(len(z))])
        d=((z[:,None]-z)**2).sum(2);np.fill_diagonal(d,np.inf)
        self.radius2=(.5*np.median(np.sqrt(d.min(1))))**2
        self.T=np.tile(np.eye(3),(len(m),1,1))
        for j,l in enumerate(m):
            I=np.flatnonzero(l>=0)
            if len(I)>=3:self.T[j,:,:2]=np.linalg.lstsq(self.x[I],z[l[I]],rcond=None)[0]
    def decode(self,plans):
        p=plans.reshape(-1,plans.shape[-1]);A=np.tile(np.eye(3),(len(p),1,1))
        for j in p.T[::-1]:A=A@self.T[j]
        out=[]
        for g in np.array_split(A,8):
            y=(self.x@g)[:,:,:2]
            d=(y*y).sum(2)[:,:,None]+(self.z*self.z).sum(1)-2*(y@self.z.T)
            out.append(np.where(d.min(2)<=self.radius2,d.argmin(2),-1))
        return np.vstack(out).reshape(plans.shape[:2]+(len(self.x),))
