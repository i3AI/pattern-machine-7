import numpy as np
from pm7.integrated.r785.unit import Reader
from pm7.integrated.r784.unit import clear
import copy

class Observer(Reader):
    def __init__(self,mode,fixed):
        super().__init__();self.mode=mode;self.fixed=fixed
        self.ask=np.zeros(16);self.surprise=np.zeros(16)
    def inspect(self,options,explore):
        # The unused fields in the 783 random-choice call never select training targets.
        self.dummy=np.tile(np.arange(16),(64,1))
        self.act(self.dummy,'Random')
        if explore or self.mode=='Uniform':return options[:,:4]
        if self.mode=='Fixed':score=np.broadcast_to(self.fixed,(64,16))
        if self.mode=='Surprise':score=np.broadcast_to(self.surprise,(64,16))
        if self.mode=='Fast':score=np.broadcast_to(np.diag(self.C[0]),(64,16))
        if self.mode in ('Ask','Shift'):
            w=self.ask if self.mode=='Ask' else np.roll(self.ask,5)
            effect=self.C**2
            effect[:,np.arange(16),np.arange(16)]=0
            score=(effect@w)/np.diagonal(self.C,axis1=1,axis2=2)
        return np.take_along_axis(options,np.take_along_axis(score,options,1).argsort(1)[:,-4:],1)
    def learn(self,a,values):
        self.infer(self.dummy,a,values)
        self.ask=self.v[3::4].var(2).mean(0)
        errors=(values-np.take_along_axis(self.v[:,:,0],a,1))**2
        for i in range(64):self.surprise[a[i]]=errors[i]
    def test(self,q,read):
        u=copy.deepcopy(self);clear(u)
        a=u.act(q,'Goal');p=u.infer(q,a,read(a))
        i=np.arange(3,60,4)
        future=np.take_along_axis(u.v[i+4,:,2],q[i,:4],1)
        return a[i],p[i],future
