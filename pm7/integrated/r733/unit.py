import numpy as np
from pm7.integrated.r732.unit import forecast
from pm7.integrated.r726.unit import bias
class Fit:
    def __init__(self,n,m):
        self.g=.1*np.eye(n);self.b=np.zeros((n,m))
    def predict(self,x):return x@np.linalg.solve(self.g,self.b)
    def add(self,x,y):self.g+=x.T@x;self.b+=x.T@y
class Wiring:
    def __init__(self,net):
        i,j=net.roles
        self.machine=net.base.agent.slots[i]
        body=net.base.high[j][1]
        assert not body.old
        self.w=body.model.encoder(0).w;self.h=body.fits[0].fit()
        self.links=[Fit(36,1),Fit(72,1)]
        self.other=[Fit(6,6),Fit(13,6),Fit(19,6)]
    def body(self,s,m):
        a=bias(np.concatenate([s,m],-1))@self.w
        return bias(a.clip(min=0))@self.h
    def derivative(self,s,m):
        a=bias(np.r_[s,m])@self.w
        return (self.w[6:12]*(a>0))@self.h[:8]
    def learn(self,x,s,y):
        p=forecast(self.machine,x[None])[0]
        for f,q in zip(self.links,[p,x]):
            w=np.linalg.solve(f.g,f.b).reshape(-1,6)
            m=q@w
            j=self.derivative(s,m)
            a=(q[:,None,None]*j).reshape(-1,6).T
            f.add(a,(y-self.body(s,m)+m@j)[:,None])
        z=self.body(s,np.zeros(6))
        for f,q,t in zip(self.other,[p,bias(np.r_[p,s]),bias(np.r_[x,s])],[y-z,y,y]):
            f.add(q[None],t[None])
    def issue(self,x,s,rotation):
        p=forecast(self.machine,x)
        links=[q@np.linalg.solve(f.g,f.b).reshape(-1,6) for f,q in zip(self.links,[p,x])]
        r,e,b=self.other
        preds=[self.body(s,z) for z in links+[p,p@rotation]]
        preds+=[self.body(s,p*0)+r.predict(p),e.predict(bias(np.concatenate([p,s],-1))),b.predict(bias(np.concatenate([x,s],-1))),p*0]
        return np.stack(preds,1),p,links[0]
