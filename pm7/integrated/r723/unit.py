import numpy as np
from pm7.integrated.r721.unit import Ridge
def fit(g,b):return np.linalg.solve(g+.01*np.eye(len(g)),b)
def top(g,d):return np.linalg.eigh((g+g.T)*.5)[1][:,-d:]
def directions(g,b,d):
    w=fit(g,b)
    return np.linalg.qr(w@top(w.T@g@w,d))[0]
class Net:
    def __init__(self,k,i):
        self.m=Ridge(193,1)
        self.n=0
        self.rand=np.linalg.qr(np.random.default_rng([723,k,i]).normal(size=(64,8)))[0]
    def learn(self,t):
        self.m.add(t,np.ones((len(t),1)));self.n+=len(t)
    def state(self):
        avg=self.m.b[:,0]/self.n
        return avg,self.m.g-self.n*np.outer(avg,avg)
    def bases(self,c,d):
        x=c[:64,:64];a=c[:64,64:128]
        b=directions(c[64:128,64:128],c[64:128,128:192],d)
        return [directions(x,a@b,d),directions(x,a,d),directions(x,c[:64,128:192],d),
                top(x,d),self.rand[:,:d],np.eye(64),np.zeros((64,0)),directions(x,a@np.roll(b,1,0),d)]
    def predict(self,x,d):
        avg,c=self.state()
        p=[];codes=[]
        for r in self.bases(c,d):
            z=(x-avg[:64])@r
            w=fit(r.T@c[:64,:64]@r,r.T@c[:64,64:]) if r.shape[1] else np.empty((0,129))
            p.append(avg[64:]+z@w);codes.append(z)
        return np.stack(p,1),codes
