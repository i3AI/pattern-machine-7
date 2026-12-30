import numpy as np
def soft(v):
    a=np.exp(v-v.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def hist(x,v):
    x[...,1:13]=x[...,5:17].copy();x[...,13:]=v
def features(shape):
    x=np.zeros((*shape,17));x[...,0]=1
    return x
def init(r):
    w=r.normal(0,.1,(12,4,17,4))
    return np.concatenate([w,w])
class Population:
    def __init__(self,W):
        self.W=W
        self.prec=np.broadcast_to(np.eye(17),W.shape[:-1]+(17,)).copy()
        self.avg=np.full(W.shape[:-2],.25)
    def predict(self,x,extra=0):
        prior=soft(4*(self.avg+extra))
        pred=(x[...,None,None,:]@self.W)[...,0,:]
        return x.copy(),pred,prior
    def learn(self,rec,y,fixed=0):
        x,p,a=rec
        delta=y[...,None,:]-p
        quality=soft(-16*(delta**2).mean(-1))
        w=quality*a;w/=w.sum(-1,keepdims=True)
        if fixed:w[-fixed:]=a[-fixed:]
        self.avg+=(quality-self.avg)/8
        v=self.prec@x[...,None,:,None]
        gain=v*w[...,None,None]/(1+w[...,None,None]*(x[...,None,None,:]@v))
        self.prec-=gain@v.swapaxes(-1,-2)
        # Credit uses issued errors. Least squares needs current weights.
        innovation=y[...,None,None,:]-x[...,None,None,:]@self.W
        self.W+=gain@innovation
        return quality,w
def mix(record):
    x,p,a=record
    return (p*a[...,None]).sum(-2)
class Circuit:
    def __init__(self,r):
        W=np.broadcast_to(init(r),(6,24,4,17,4)).copy();W[4:]=0
        self.base=Population(W);self.route=init(r)[:,:,:,0]
        self.upper=Population(np.broadcast_to(init(r),(2,24,4,17,4)).copy())
        self.slow=features((2,24));self.old=None
        self.count=0;self.total=np.zeros((2,24,4));self.queue=[]
        self.extra=np.zeros((6,24,4));self.pending={}
    def issue(self,t,h,x,source):
        rec=self.base.predict(np.broadcast_to(x,(6,24,17)),self.extra)
        a=rec[2];a[3]=np.eye(4)[np.einsum('nkf,nf->nk',self.route,x).argmax(1)]
        a[4]=np.eye(4)[0];a[5]=np.eye(4)[source]
        self.pending[t+h]=rec
        return rec
    def observe(self,t,y):
        if t not in self.pending:return
        q,w=self.base.learn(self.pending.pop(t),y,3)
        self.total+=q[[0,2]];self.count+=1
        if self.count%8==0:
            z=self.total/8;self.total.fill(0)
            if self.old is not None:self.upper.learn(self.old,z)
            hist(self.slow,z);self.old=self.upper.predict(self.slow)
            result=mix(self.old)
            self.extra[0]=result[0]
            if len(self.queue)==4:self.extra[2]=self.queue.pop(0)
            self.queue.append(result[1])

