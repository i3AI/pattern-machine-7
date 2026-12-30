"""Estimate uncertainty from local disagreements and delayed independent evidence."""
import numpy as np

class Precision:
    def __init__(self):
        self.total=np.zeros((4,4))
    def infer(self,prior,base,slope,seen):
        p,q,a,b=self.total
        var=np.maximum(.0001,np.divide(p,q,out=np.ones_like(p),where=q>0))
        mix=np.clip(np.divide(a,b,out=np.full_like(a,.5),where=b>0),0,1)
        x=slope[:,:,:3]
        r=seen-base[:,:,:3]
        power=(x*x).sum(2)
        z=(x*r).sum(2)/np.maximum(power,1e-8)
        noise=np.maximum(1e-6,((r-x*z[:,:,None])**2).sum(2)/2)
        gain=var*power/(var*power+noise)
        codes=np.stack([prior+gain*(z-prior),prior,z,(prior+z)/2,prior+mix*(z-prior)],1)
        return codes,gain,noise,var.copy()
    def update(self,codes,base,slope,truth):
        x=slope[:,:,3:]
        r=truth[:,:,3:]-base[:,:,3:]-x*codes[:,1,:,None]
        def pairs(v):
            i,j=np.triu_indices(5,1)
            return (v[:,:,i]*v[:,:,j]).sum((0,2))
        d=x*(codes[:,2]-codes[:,1])[:,:,None]
        self.total+=np.stack([pairs(x*r),pairs(x*x),(d*r).sum((0,2)),(d*d).sum((0,2))])
