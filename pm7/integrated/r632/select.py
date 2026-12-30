import numpy as np
from pm7.integrated.r631.adapt import fit,grad,Adam

def propose(X,Y,Q,I,y,b,B):
    fits=[fit(x,t,b,B) for x,t in zip(X,Y)]
    W=np.stack([w for w,z,s in fits]+[b])
    F=W@Q.T
    residual=F[:,I]-y
    a=-(residual**2).sum(1)/.08
    p=np.exp(a-a.max());p/=p.sum()
    return p@F,p,F,(fits,residual)

def backward(Q,I,H,t,b,B,result):
    pred,p,F,(fits,residual)=result
    e=(pred[H]-t)/len(H)
    da=p*((F[:,H]-pred[H])@e)
    v=p[:,None]*(Q[H].T@e)-(2/.08)*da[:,None]*(residual@Q[I])
    db=v[-1].copy();dB=np.zeros_like(B)
    for j,(_,z,s) in enumerate(fits):
        g,h=grad(v[j],b,B,z,s)
        db+=g;dB+=h
    return db,dB

class Receiver:
    def __init__(self,B):
        self.b=Adam(np.zeros(9));self.B=Adam(B);self.r=Adam(np.zeros(9));self.fixed=B
    def issue(self,X,Y,Q,I,y):
        b,B=self.b.w,self.B.w
        live=propose(X,Y,Q,I,y,b,B)
        random=propose(X,Y,Q,I,y,self.r.w,self.fixed)
        frozen=propose(X,Y,Q,I,y,*getattr(self,'snapshot',(b,B)))
        full=propose(X,Y,Q,I,y,np.zeros(9),np.eye(9))
        local=Q@fit(Q[I],y,np.zeros(9),np.eye(9))[0]
        self.cache=Q,I,live,random
        return [live[0],local,live[2].mean(0),random[0],frozen[0],full[0]],live[2],np.stack([x[1] for x in [live,random,frozen,full]])
    def update(self,H,t):
        Q,I,live,random=self.cache
        g,h=backward(Q,I,H,t,self.b.w,self.B.w,live)
        self.b.update(g);self.B.update(h)
        self.r.update(backward(Q,I,H,t,self.r.w,self.fixed,random)[0])
        if self.b.t==768:self.snapshot=self.b.w.copy(),self.B.w.copy()
