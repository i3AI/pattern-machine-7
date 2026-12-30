import numpy as np
E=np.eye(6)
def norm(a):
    t=a.sum(-1,keepdims=True)
    return np.divide(a,t,out=np.full_like(a,1/6,dtype=float),where=t>0)
def pair(x,y):
    return (x[...,None]*y[...,None,:]).reshape(*x.shape[:-1],-1)
def join(p):
    return pair(p[:,0],p[:,1])
def combine(p):
    z=p[:,0]
    for t in range(1,p.shape[1]):
        z=sum(z[:,i,None]*np.roll(p[:,t],i,axis=1) for i in range(6))
    return z
class Bank:
    def __init__(self,n):
        self.c=np.zeros((n,6))
    def learn(self,x,y):
        self.c*=.95
        self.c+=x.T@E[y]
    def issue(self,x):return x@norm(self.c)
class Net:
    def __init__(self):
        self.low=np.zeros((2,36,6))
        self.mid=Bank(36);self.high=Bank(36);self.flat=Bank(1296)
        self.given=Bank(36);self.raw={};self.step=0
    def singles(self,c,k,y):
        self.low*=.84
        np.add.at(self.low,(c,k,y),1)
    def train(self,batch):
        (c,x,y),(d,u,z),(h,v,r,priv)=batch
        a=norm(self.low)
        p=a[d[:,None],u]
        q=a[h[:,None],v]
        l=join(q[:,:2]);m=join(q[:,2:])
        self.high.learn(pair(self.mid.issue(l),self.mid.issue(m)),r)
        self.mid.learn(join(p),z)
        self.flat.learn(pair(l,m),r)
        self.given.learn(join(E[priv]),r)
        self.step+=1
        for t,j in zip(zip(h,*v.T),r):
            if t not in self.raw:self.raw[t]=np.zeros(6)
            self.raw[t][j]+=.95**(-self.step)
        self.singles(c,x[:,0],y)
    def issue(self,c,x,priv,frozen):
        a=norm(self.low)[c,x]
        l=join(a[:,:2]);m=join(a[:,2:])
        u=self.mid.issue(l);v=self.mid.issue(m)
        raw=norm(np.array([self.raw.get((c,*t),np.zeros(6)) for t in x]))
        b=frozen[c,x]
        old=pair(self.mid.issue(join(b[:,:2])),self.mid.issue(join(b[:,2:])))
        return np.stack([self.high.issue(pair(u,v)),combine(a),self.flat.issue(pair(l,m)),raw,self.high.issue(pair(np.roll(u,1,1),np.roll(v,1,1))),self.high.issue(old),self.given.issue(join(E[priv]))],1),a,np.stack([u,v],1)
