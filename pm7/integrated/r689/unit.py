import numpy as np

class Net:
    def __init__(self,k,src):
        rng=np.random.default_rng([689,k,1])
        u=rng.uniform(-.2,.2,24)
        self.count=1+np.stack([u,-u])
        self.w=np.repeat((self.count/2)[None],6,0)
        self.w[1,0]=1;self.w[1,1]=0
        for i,z in [(2,rng.permutation(src)),(3,src)]:
            self.w[i]=np.eye(2)[z].T
        self.mass=np.full((6,2,24),2.)
        self.sum=self.mass*rng.uniform(-.2,.2,(1,2,24))
        self.p=np.zeros((6,2,32))
        self.keep=np.tile([.96,.78],(6,1))[:,:,None];self.keep[1]=.87
        self.cross=np.zeros((24,24));self.total=np.zeros_like(self.cross)
    def cluster(self):
        C=self.cross+self.cross.T;N=self.total+self.total.T
        C=C/np.maximum(N,1);np.fill_diagonal(C,0)
        A=abs(C);d=np.maximum(A.sum(1),1e-9)**-.5
        v=np.linalg.eigh(A*d[:,None]*d[None,:])[1][:,-2]
        groups=np.argsort(v).reshape(2,12)
        self.w[5]=0
        for i,g in enumerate(sorted(groups,key=lambda g:-A[np.ix_(g,g)].mean())):
            self.w[5,i,g]=1
            s=np.sign(np.linalg.eigh(C[np.ix_(g,g)])[1][:,-1])
            self.sum[5,i,g]=self.mass[5,i,g]*.8*s
        self.p[5]=0
    def block(self,x,y,target,train,visible=None):
        if visible is None:visible=np.ones_like(y)
        R=self.sum/self.mass
        r=R[:,:,x];w=self.w[:,:,x]
        prior=np.empty_like(r);other=np.empty_like(r);post=np.empty_like(r)
        for t in range(16):
            p=prior[:,:,t]=self.keep*self.p
            Y=y[t]*visible[t]
            v=w[:,:,t]*(1+p*r[:,:,t]*Y)
            q=other[:,:,t]=v[:,::-1]
            self.p=post[:,:,t]=(p*(q+w[:,:,t])+Y*r[:,:,t]*w[:,:,t])/(v+q)
        msg=self.w[:,:,target]*R[:,:,target]
        pred=.5+.5*(post*msg).sum(1)
        if train:
            F=0.;counts=np.empty_like(r);sign=np.empty_like(r)
            for t in range(15,-1,-1):
                p=prior[:,:,t];Y=y[t]
                u=other[:,:,t];a=w[:,:,t];b=r[:,:,t]*Y
                cavity=(p+F)/(1+p*F)
                den=u+a*(1+b*cavity)
                counts[:,:,t]=a*(1+b*cavity)/den
                sign[:,:,t]=a*(r[:,:,t]+cavity*Y)/den
                ratio=a*b/(u+a)
                F=self.keep*(ratio+F)/(1+ratio*F)
            ix=(x+np.arange(12).reshape(6,2,1,1)*24).ravel()
            def add(z):return np.bincount(ix,z.ravel(),288).reshape(6,2,24)
            hops=add(counts);self.mass+=hops;self.sum+=add(sign)
            self.count+=hops[0];self.w[0]=self.count/self.count.sum(0)
            ix=(24*x[:-1]+x[1:]).ravel()
            self.cross+=np.bincount(ix,(y[:-1]*y[1:]).ravel(),576).reshape(24,24)
            self.total+=np.bincount(ix,minlength=576).reshape(24,24)
        return np.concatenate([pred,np.full_like(pred[:1],.5)]),[prior,w,r,post,self.w[:,:,target],R[:,:,target]]

