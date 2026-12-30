import numpy as np

def encode(x,y):
    return (x.swapaxes(-1,-2)@y/x.shape[-2]).reshape(*x.shape[:-2],16)

class Moments:
    def __init__(self,n):
        self.n=n; d=16*n
        self.count=0;self.sum=np.zeros((2,d))
        self.xx=np.zeros((d,d));self.xy=self.xx.copy()
    def add(self,x,y):
        a=x.flatten();b=y.flatten()
        self.count+=1;self.sum+=np.stack([a,b])
        self.xx+=np.outer(a,a);self.xy+=np.outer(a,b)
    def centered(self):
        a,b=self.sum/self.count
        return a,b,self.xx/self.count-np.outer(a,a),self.xy/self.count-np.outer(a,b)

class Unit:
    def __init__(self,n,r):
        self.n=n
        self.stats=[Moments(n),Moments(n)]
        self.joint=Moments(2*n)
        z=r.normal(size=(2,n,16))
        self.random=z/np.linalg.norm(z,axis=2,keepdims=True)
    def observe(self,x,y):
        u=encode(x,y)
        for j,v in enumerate(u):self.stats[j].add(*v)
        if len(u)==2:self.joint.add(*np.concatenate(u,axis=1))
    def basis(self,j):
        C=self.stats[j].centered()[3]
        block=np.stack([C[i:i+16,i:i+16] for i in range(0,len(C),16)])
        return np.linalg.eigh(block+block.transpose(0,2,1))[1][:,:,-1]
    def predict(self,s,t,x,y,q):
        n=self.n;d=16*n
        z=encode(x,y)
        if s==t:a,b,C,D=self.stats[s].centered()
        else:
            a,b,C,D=self.joint.centered()
            i=slice(s*d,(s+1)*d);j=slice(t*d,(t+1)*d)
            a,b,C,D=a[i],b[j],C[i,i],D[i,j]
        def project(V):return (np.eye(n)[:,:,None]*V).reshape(n,d).T
        def fit(P,Q):
            return np.linalg.solve(P.T@C@P+.05*np.eye(P.shape[1]),P.T@D@Q)
        def read(v,P,Q):
            return b+((v.reshape(len(v),d)-a)@P)@fit(P,Q)@Q.T
        P,Q=project(self.basis(s)),project(self.basis(t))
        maps=np.stack([read(z,P,Q),np.broadcast_to(b,(len(z),d)),
            read(z,project(self.random[s]),project(self.random[t])),
            read(np.roll(z,1,axis=1),P,Q),read(z,np.eye(d),np.eye(d))],1)
        return q[:,None]@maps.reshape(len(q),5,n,4,4)
