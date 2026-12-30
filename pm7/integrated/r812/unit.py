from pm7.integrated.r811.unit import *

def halves(x,y):
    return (x.reshape(*x.shape[:-2],2,2,4).swapaxes(-1,-2)@y.reshape(*x.shape[:-2],2,2,4)/2).reshape(*x.shape[:-2],2,16)

def learn(z,s,old):
    mean=[];basis=[];scale=[]
    for i in range(8):
        p=z[:,i] if i<4 else z[s==i-4,4]
        a,b=(p-p.mean(0)).transpose(1,0,2)
        c=a.T@b
        d=np.linalg.eigh(c+c.T)[1][:,-1]
        if old is not None and d@old[i]<0:d=-d
        mean.append(p.mean((0,1)));basis.append(d)
        scale.append(max(1e-5,np.std(p.mean(1)@d)))
    return np.stack(mean),np.stack(basis),np.array(scale)

def send(z,s,code):
    a,d,h=code
    j=np.column_stack([np.broadcast_to(np.arange(4),(len(s),4)),4+s])
    return ((z.mean(2)-a[j])*d[j]).sum(2)/h[j]

def links(m,s):
    n=len(s)
    if not n:return np.zeros((4,4)),np.zeros(16,bool)
    u=m[:,:4];v=4*m[:,4:5]*(s[:,None]==np.arange(4))
    z=(u.reshape(-1,4,4).transpose(0,2,1)@v.reshape(-1,4,4)/4).reshape(-1,2,16)
    q=(z-z.mean(0)).prod(1).mean(0)
    keep=np.zeros(16,bool);idx=np.argsort(-q)[:3];keep[idx]=q[idx]>0
    return z.mean((0,1)).reshape(4,4),keep

class Live:
    def __init__(self,prior):
        self.prior=tuple(v.reshape((8,-1)) if v.ndim==3 else v.ravel() for v in [prior.mean,prior.basis,prior.std])
        self.h=np.zeros((6,16));self.codes=None
        self.buffer=[]
    def refit(self,i):
        z,s,m=map(np.stack,zip(*self.buffer))
        current=learn(z,s,None if self.codes is None else self.codes[0][1])
        frozen=self.codes[2] if i>2048 else current
        self.codes=[current,current,frozen,current,current,self.prior]
        A=[];D=[]
        for j,c in enumerate(self.codes):
            if j==1:
                skip=128 if i<=2048 else 0
                a,d=links(m[skip:],s[skip:])
            else:a,d=links(send(z,s,c),s)
            if j==3:a*=0
            if j in (3,4):d[:]=False
            A.append(a);D.append(d)
        self.A=np.stack(A);self.D=np.stack(D)
        self.h*=self.D
        self.a,self.d,self.std=map(np.stack,zip(*self.codes))
    def read(self,j,x):
        a=x@self.a[:,4+j].reshape(6,4,4)
        d=x@self.d[:,4+j].reshape(6,4,4)*self.std[:,4+j,None,None]
        return a,d,self.v[:,j],self.U[:,:,j]
    def revise(self,j,x,y):
        a,d,v,u=self.read(j,x)
        r=((y-a)*d).sum((1,2));w=(d*d).sum((1,2))
        self.h+=u*((r-w*(v+(self.h*u).sum(1)))/(1+w*(u*u).sum(1)))[:,None]
    def step(self,z,s,x,y,t,q):
        if self.codes is None:return np.zeros((6,4,4))
        m=((z[:4].mean(1)-self.a[:,:4])*self.d[:,:4]).sum(2)/self.std[:,:4]
        self.v=np.einsum('ni,nij->nj',m,self.A)
        self.U=self.D[:,:,None]*np.repeat(m,4,axis=1)[:,:,None]*np.tile(np.eye(4),(4,1))
        self.h*=.9
        self.revise(s,x,y)
        a,d,v,u=self.read(t,q)
        return a+d*(v+(self.h*u).sum(1))[:,None,None]
    def add(self,z,s,t,q,y):
        if self.codes is not None:
            self.revise(t,q,y)
            m=send(z[None],np.array([s]),self.codes[0])[0]
        else:m=np.zeros(5)
        self.buffer.append((z,s,m))
        if len(self.buffer)>2048:self.buffer.pop(0)
