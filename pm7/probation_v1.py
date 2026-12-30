"""Time-separated evidence for admission to the permanent spatial bank."""
import numpy as np
from .consolidate_v1 import Consolidate,ridge

class Probation(Consolidate):
    def __init__(self,delay=False):
        super().__init__('validate')
        self.delay=delay
        self.clear()

    def clear(self):
        self.pending=[]
        self.t=0

    def update_block(self,x,y):
        self.t+=1
        b=self.bank
        if b.size==8:
            self.block(x,y)
            return
        h=x.transpose(1,0,2);v=y.T
        prior=(((h@b.maps()[:,:,0].T-v[:,:,None])**2).mean(1).min(1)
               if b.size else np.full(len(v),np.inf))
        pick=self.block(x,y)
        if pick>=0:
            self.pending=[]
            return dict(source='space',site=pick)
        self.pending=[p for p in self.pending if self.t-p[0]<=64]
        novel=prior>.02
        if not novel.any():return
        if self.pending:
            weights=np.stack([q[4] for q in self.pending],1)
            errors=((h[novel]@weights-v[novel,:,None])**2).mean(1)
            for q,loss in zip(self.pending,errors.min(0)):
                birth,votes,X,Y,_,site=q
                if self.t-(votes[-1] if votes else birth)>=5 and (self.delay or loss<=.02):
                    votes.append(self.t)
                    if len(votes)==3:
                        assert np.min(np.diff([birth]+votes))>=5
                        j=b.size
                        b.gram[j]+=X.T@X
                        b.cross[j]+=X.T@Y[:,None]
                        b.size+=1
                        self.pending=[]
                        return dict(source='time',site=site,birth=birth,votes=votes)
        w=ridge(h,v[:,:,None])
        eligible=np.flatnonzero(novel&((((h@w)[:,:,0]-v)**2).mean(1)<=.02))
        if len(eligible):
            j=eligible[prior[eligible].argmax()]
            self.pending.append((self.t,[],h[j].copy(),v[j].copy(),w[j,:,0].copy(),j))
            self.pending=self.pending[-32:]
