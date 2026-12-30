"""Compare admissions by corroboration, matched timing, or one per block."""
import numpy as np
from .online_spatial_v1 import OnlineSpatial,ridge

class Consolidate(OnlineSpatial):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.fallback=0

    def block(self,x,y,clock=False):
        h=x.transpose(1,0,2);v=y.T
        bank=self.bank
        if bank.size:
            e=((h@bank.maps()[:,:,0].T-v[:,:,None])**2).mean(1)
            assigned=e.argmin(1)
            novel=e.min(1)>.02
            for j in range(bank.size):
                keep=(~novel)&(assigned==j)
                if not keep.any():continue
                X=h[keep].reshape(-1,3);Y=v[keep].reshape(-1,1)
                bank.gram[j]+=X.T@X
                bank.cross[j]+=X.T@Y
        else:novel=np.ones(len(v),bool)
        if bank.size==bank.capacity or (self.mode=='clock' and not clock):return -1
        w=ridge(h,v[:,:,None])
        own=(((h@w)[:,:,0]-v)**2).mean(1)
        candidates=np.flatnonzero(novel&(own<=.02))
        if self.mode=='validate':
            if len(candidates)==0:return -1
            cost=((h@w[candidates,:,0].T-v[:,:,None])**2).mean(1)
            support=(cost<=.02)&novel[:,None]
            support[candidates,np.arange(len(candidates))]=False
            counts=support.sum(0)
            if counts.max()<3:return -1
            pick=candidates[np.lexsort((candidates,(cost*support).sum(0),-counts))[0]]
        elif len(candidates):pick=candidates[own[candidates].argmin()]
        elif self.mode=='clock':
            self.fallback+=1
            pick=own.argmin()
        else:return -1
        j=bank.size
        bank.gram[j]+=h[pick].T@h[pick]
        bank.cross[j]+=h[pick].T@v[pick,:,None]
        bank.size+=1
        return int(pick)
