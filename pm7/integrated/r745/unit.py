import numpy as np
from pm7.integrated.r741.unit import windows
class Memory:
    def __init__(self):
        self.n=np.zeros((112,112));self.s=self.n.copy();self.p=self.n.copy()
    def learn(self,x,visible):
        def pack(a):
            return np.hstack([windows(a[:,0],np.arange(248)),a[4:252].reshape(248,32),a[5:253,1:].reshape(248,24),a[8:,1:].reshape(248,24)])
        m=pack(visible.astype(float));y=pack(np.where(visible,x,0.))
        self.n+=m.T@m;self.s+=y.T@m;self.p+=y.T@y
    def read(self):
        n=self.n
        a=self.s.diagonal()/n.diagonal()
        c=(self.p-self.s*self.s.T/n)/n
        d,v=np.linalg.eigh((c+c.T)/2)
        return a,(v*np.maximum(d,0))@v.T,1/n[0,0]
def prepare(state,mode,h,mean):
    a,c,r=state
    u=c[:32,:32];v=c[:32,32:]
    w=np.linalg.solve(u+r*np.eye(32),v[:,:8])
    if mode=='Flat':w=np.eye(32)
    if mode=='Local':w*=0
    g=w.T@u@w;f=w.T@v;b=np.linalg.solve(g+r*np.eye(len(g)),f)
    prior=a[32:]+(h-a[:32])@w@b
    S=c[32:,32:]-b.T@f-f.T@b+b.T@g@b
    W=np.linalg.solve(S[:8,:8]+r*np.eye(8),S[:8,8:])
    p=prior[:,8:]+(mean-prior[:,:8])@W
    R=S[8:,8:]-S[8:,:8]@W-W.T@S[:8,8:]+W.T@S[:8,:8]@W
    return p,R,r
def answer(prep,l,y,t,mode):
    p,R,r=prep
    z=p[:,24:].copy()
    D=R[:24,:24].reshape(3,8,3,8);C=R[:24,24:].reshape(3,8,48)
    delta=y-np.einsum('ni,nij->nj',l,p[:,:24].reshape(-1,3,8))
    if mode=='Separate':
        B=np.stack([np.linalg.solve(D[i,:,i]+r*np.eye(8),C[i]) for i in range(3)])
        z+=np.einsum('ni,nj,ijk->nk',l,delta,B,optimize=True)
    elif mode!='Mean':
        G=np.einsum('ni,iajb,nj->nab',l,D,l,optimize=True)
        weight=np.linalg.solve(G+r*np.eye(8),delta[:,:,None])[:,:,0]
        z+=np.einsum('ni,nj,ijk->nk',l,weight,C,optimize=True)
    return np.einsum('nhj,nhjk->nhk',t,z.reshape(-1,2,3,8))

