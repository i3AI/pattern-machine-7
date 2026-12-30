import numpy as np
def bias(x):return np.column_stack([x,np.ones(len(x))])
class Scheduler:
    def __init__(self,k):
        self.r=np.random.default_rng([780,k]);self.last=np.zeros((1,48))
        self.G=[np.zeros((d,d)) for d in (49,1,17,17)]
        self.C=[np.zeros((d,3)) for d in (49,1,17,17)]
    def decide(self,forecasts,recent):
        X=forecasts.reshape(-1,48);A=[bias(X),np.ones((len(X),1)),bias(recent),bias(X[:,:16])]
        B=[np.linalg.solve(g+.5*np.eye(len(g)),c) for g,c in zip(self.G,self.C)]
        E=np.stack([x@b for x,b in zip(A,B)]+[bias(np.vstack([self.last,X[:-1]]))@B[0]],1)
        self.last=X[-1:]
        return E,np.column_stack([E.argmax(2),self.r.integers(3,size=len(X)),np.tile(np.arange(3),(len(X),1))]),A
    def learn(self,design,loss):
        for j,x in enumerate(design):
            self.G[j]=.9*self.G[j]+x.T@x
            self.C[j]=.9*self.C[j]+x.T@loss
