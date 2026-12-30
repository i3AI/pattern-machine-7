import numpy as np
from pm7.integrated.r664.gate import Network,parameters
from pm7.integrated.r663.unit import Layer

class System:
    def __init__(self,k,w):
        par=parameters(200+k,w)
        self.fast=[Network(par,5) for i in range(2)]
        self.fast[1].mode=1
        self.fixed=par[-1]
        self.slow=None
    def observe(self,x):
        return list(zip(*(m.predict(x) for m in self.fast)))
    def forecast(self,x,coords,vals):
        def pool(z):return (z.reshape(4,64,-1)[:,:32]**2).mean(1)
        z,o=[v[-1] for v in vals]
        features=[pool(z),pool(o),pool(x),pool(x@self.fixed),z[31::64]**2,pool(coords),np.empty((4,0))]
        a=[np.column_stack([v,np.ones(4)]) for v in features]
        if self.slow is None:self.slow=[Layer(np.zeros((v.shape[1],2))) for v in a]
        return a,np.stack([v@l.w for v,l in zip(a,self.slow)],1)
    def learn(self,a,p,y):
        for i,l in enumerate(self.slow):l.update(a[i],np.sign(y-p[:,i]))
