"""One learner for streams with different numbers of probes."""
import numpy as np
from .hierarchy_v1 import Hierarchy
from .precision_v1 import Precision

class Partial(Hierarchy):
    def observe_available(self,commands,readings):
        states=[];forecasts=[]
        for u,x,y in zip(self.lower,commands,readings):
            a,_,_,p=u.observe(x.reshape(-1,4),y.reshape(-1,1))
            states.append(a.reshape(y.shape).mean(1))
            forecasts.append(p.reshape(y.shape))
        z=np.column_stack(states)
        a,b,g,p=self.upper.observe(z[:,:4],z[:,4:])
        h=np.vstack([self.tail,np.column_stack([a,b,g])]);self.tail=h[-7:].copy()
        return np.lib.stride_tricks.sliding_window_view(h,8,axis=0).mean(2),z,p,forecasts

class Calibration(Precision):
    def update(self,codes,base,slope,truth):
        x=slope[:,:,3:]
        r=truth[:,:,3:]-base[:,:,3:]-x*codes[:,1,:,None]
        def pairs(v):
            i,j=np.triu_indices(v.shape[-1],1)
            return (v[:,:,i]*v[:,:,j]).sum((0,2))
        d=x*(codes[:,2]-codes[:,1])[:,:,None]
        self.total+=np.stack([pairs(x*r),pairs(x*x),(d*r).sum((0,2)),(d*d).sum((0,2))])
