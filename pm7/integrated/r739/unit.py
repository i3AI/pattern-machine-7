import numpy as np
def center(x):return x-x.mean(0)
def fit(x,y):
    x=center(x);y=center(y)
    if x.shape[1]>len(x):return x.T@np.linalg.solve(x@x.T+np.eye(len(x)),y)
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
def forward(x,y):
    j=np.arange(len(y)-47)
    return fit(x[j],y[j[:,None]+np.arange(48)].reshape(len(j),-1)).reshape(x.shape[1],48,6)
def shapes(w):
    return np.linalg.svd(w.transpose(0,2,1).reshape(-1,48),full_matrices=False)[2][:6].T
def joint(hist,target,basis):
    q=hist.transpose(0,2,1)@basis
    w=fit(q.reshape(len(q),-1),target).reshape(q.shape[1],q.shape[2],6)
    return basis@w
class Memory:
    def __init__(self,x,y):
        self.old=forward(x,y);self.basis=shapes(self.old)
        self.cos=np.linalg.qr(np.cos(np.pi*(np.arange(48)[:,None]+.5)*np.arange(6)/48))[0]
        self.delays=np.eye(48)[:,[0,1,3,7,15,31]]
    def read(self,x,y,given):
        hist=x[np.arange(-384,0)[:,None]-np.arange(48)]
        fresh=forward(x[-431:],y[-431:])
        def apply(q):return joint(hist,y[-384:],q)
        return np.stack([apply(self.basis),apply(self.cos),apply(self.delays),apply(np.eye(48)),fresh,apply(shapes(fresh)),self.old,apply(np.linalg.qr(given)[0])])

