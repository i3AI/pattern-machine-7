import numpy as np
def fit(x,y,l=1.):
    return np.linalg.solve(x.swapaxes(-1,-2)@x+np.eye(x.shape[-1])*l,x.swapaxes(-1,-2)@y)

def candidates(x,signs):
    c=fit(x,signs,8)
    return c/np.maximum(1e-12,np.linalg.norm(c,axis=0))
def offers(W,c):
    a=np.tile(W,(9,1,1))
    for j in range(8):a[1+j,:,j//2]=c[:,j%2]
    return a
class Reader:
    def __init__(self):
        self.w=np.zeros((4,2))
    def compare(self,z,y):
        w=fit(z[:,:160],y[:160])
        return np.mean((z[:,160:]@w-y[None,160:])**2,axis=(1,2))
    def refresh(self,z,y):
        self.w=fit(z,y)
        residual=z@self.w-y
        off=residual[:,None,:]-z[:,:,None]*self.w
        return np.maximum(0,(off**2).mean((0,2))-(residual**2).mean())
class Unit:
    def __init__(self,initial,mode):
        self.W=initial.copy();self.mode=mode;self.readers=[Reader(),Reader()]
        self.cost=np.zeros((2,4));self.proposal=None
    def predict(self,x):
        z=x@self.W
        return z,z@np.column_stack([r.w for r in self.readers])
    def learn(self,x,r,y,issued,first):
        receiver=self.readers[r]
        sign=np.sign(y-issued)
        locked=self.mode==3 or (self.mode==2 and r==1)
        new=None
        if not locked:
            if self.mode==4:
                top=np.argsort(-((x[1:]-x[:-1])**2).mean(0))[:2]
                new=np.eye(x.shape[1])[:,top]
            else:new=candidates(x,sign)
        i=0;loss=np.zeros(9);fee=np.zeros(9)
        if not first and not locked:
            options=offers(self.W,self.proposal)
            loss=receiver.compare(x@options,y)
            if self.mode!=1:fee[1:]=np.repeat(self.cost[1-r],2)
            i=int(np.argmin(loss+fee))
            self.W=options[i].copy()
        self.cost[r]=receiver.refresh(x@self.W,y)
        self.proposal=new
        return i,loss,fee
class Archive:
    def __init__(self,n):
        self.W=np.zeros((n,4));self.data=[[],[]]
    def predict(self,x):
        z=x@self.W
        return z,z
    def learn(self,x,r,y):
        self.data[r]=(self.data[r]+[np.column_stack([x,y])])[-8:]
        a=np.vstack(self.data[r])
        self.W[:,2*r:2*r+2]=fit(a[:,:-2],a[:,-2:],8)

