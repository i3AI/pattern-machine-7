import numpy as np
from pm7.integrated.r653.bank import fit,stats

class Switch:
    def __init__(self,clock):
        self.clock=clock;self.S=np.zeros((6,2,17,21))
        self.i=0;self.age=np.full(6,-1);self.gain=np.zeros(7)
    def finish(self,n,X,Y,p,candidate,ready,S):
        d=((p-Y)**2).mean(-1).sum(-1)
        self.gain=np.maximum(0,self.gain+d[self.i]-d)
        self.gain[:6][self.age<0]=0
        if not ready:self.gain[6]=0
        self.S[self.i]+=S;self.age[self.i]=n
        admit=False
        if not self.clock or n%8==7:
            j=self.gain.argmax()
            if self.gain[j]>.8:
                if j==6:
                    j=np.where(np.arange(6)==self.i,n+1,self.age).argmin()
                    self.S[j]=candidate;self.age[j]=n;admit=True
                self.i=j;self.gain.fill(0)
            if self.clock:self.gain.fill(0)
        if n%8==7:self.gain[6]=0
        return admit

def batch(b,X,Y,ids,n):
    cand=b['candidate'];S=stats(X,Y);out=[];trace=[]
    for m in b['banks']:
        w=fit(np.concatenate([m.S[:,0],cand[None,0]]))
        p=X[0]@w
        i=m.i
        out.append(np.stack([p[i],X[1]@fit(m.S[i,1])]))
        admit=m.finish(n,X,Y,p,cand,n>=8,S)
        trace.append((i,int(m.i),int(admit)))
    out.append(X@fit(cand))
    for a,g in zip(b['direct'],ids):
        pred=np.zeros((2,8,4))
        for j in np.unique(g):
            mask=g==j
            pred[:,mask]=X[:,mask]@fit(a[j])
            a[j]+=stats(X[:,mask],Y[mask])
        out.append(pred)
    b['buffer'][n%8]=S
    if n%8==7:b['candidate']=b['buffer'].sum(0)
    return np.stack(out,1),trace

def start():
    return dict(banks=[Switch(False),Switch(True)],candidate=np.zeros((2,17,21)),buffer=np.zeros((8,2,17,21)),direct=[np.zeros((n,2,17,21)) for n in [1,2,4]])

