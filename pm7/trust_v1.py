"""Use delayed, uncorrected messages to assess benefit of an outside forecast."""
import numpy as np

class Trust:
    def __init__(self,past,remote):
        ends=past[:-1:64,None,:]
        future=past[1:].reshape(len(ends),64,-1)
        self.decay=np.clip((ends*future).sum((0,2))/(ends**2).sum(),0,1)
        local=ends*self.decay[None,:,None]
        self.total=self.stats(local,remote.reshape(local.shape),future)*5/len(ends)
        self.fixed=self.weight()
        self.last=past[-1].copy()
    @staticmethod
    def stats(local,remote,actual):
        d=remote-local
        return np.array([(d*(actual-local)).sum(),(d*d).sum()])
    def weight(self):
        return float(np.clip(self.total[0]/max(self.total[1],1e-10),0,1))
    def predict(self,remote):
        local=self.decay[:,None]*self.last
        return np.stack([local+self.weight()*(remote-local),local,
                         local+self.fixed*(remote-local),remote],axis=1)
    def update(self,remote,actual):
        self.total=.8*self.total+self.stats(self.decay[:,None]*self.last,remote,actual)
        self.last=actual[-1].copy()
