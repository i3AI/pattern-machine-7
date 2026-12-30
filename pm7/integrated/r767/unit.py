import numpy as np
from pm7.integrated.r766.unit import Unit,bias
def recode(x,W):
    z=np.tanh(bias(np.column_stack([x[:,:-1].reshape(-1,16),x[:,1:].reshape(-1,16)]))@W[0])
    for w in W[1:]:z=np.tanh(bias(z.reshape(-1,8))@w)
    return z
class Buffer:
    def __init__(self,k,j):
        self.d=2**j;self.r=np.random.default_rng([767,k,j])
        self.n=0;self.pending=None
        self.x=np.empty((512,self.d+1,16));self.codes=np.empty((512,4,4));self.y=np.empty((512,16))
        self.log=[]
    def evaluate(self,X,Z,Y,weights):
        m=min(512,self.n);out=[]
        for l in range(4):
            a=bias(Z[:,l])
            for b in ([True,False] if l in (0,3) else [True]):
                v=recode(self.x[:m],weights[l]) if b else self.codes[:m,l]
                M=bias(v)
                out.append((a@np.linalg.solve(M.T@M+.5*np.eye(5),M.T@self.y[:m])).clip(0,1))
        for x,z,y in ([(self.pending[0],self.pending[1],Y[0])] if self.pending is not None else [])+list(zip(X[:-1],Z[:-1],Y[1:])):
            self.n+=1
            i=self.n-1 if self.n<=512 else int(self.r.integers(self.n))
            self.log.append(i)
            if i<512:self.x[i]=x;self.codes[i]=z;self.y[i]=y
        self.pending=(X[-1].copy(),Z[-1].copy())
        return np.stack(out,1)
class Replay:
    def __init__(self,k):
        self.models=[Unit(s,k) for s in ('Joint','Local','Shift','Fixed','Reference')]
        self.buffers=[Buffer(k,j) for j in range(3)]
        self.last=np.zeros((4,16))
    def block(self,x):
        history=np.vstack([self.last,x]);self.last=x[-4:].copy()
        p,state=zip(*(m.block(x) for m in self.models))
        out=[]
        for j,b in enumerate(self.buffers):
            d=b.d;X=history[np.arange(d+3,68,d)[:,None]+np.arange(-d,1)]
            Z=np.stack([s[1][[0,64,96][j]:[64,96,112][j]] for s in state[:4]],1)
            W=[np.split(s[0],[33,42])[:j+1] for s in state[:4]]
            new=b.evaluate(X,Z,x[d-1::d],W)
            out.append(np.concatenate([new,p[0][j][:,None],p[-1][j][:,None]],1))
        return out,np.stack([np.vstack(s) for s in state[:4]])
