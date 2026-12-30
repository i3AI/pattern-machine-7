import numpy as np
from pm7.integrated.r764.unit import Fusion

def choose(S,targets,options):
    V=S.copy();a=options.copy();sel=[]
    for j in range(4):
        score=np.diag(V)[a] if targets is None else (V[targets][:,a]**2).sum(0)/np.diag(V)[a]
        q=score.argmax();i=a[q];sel.append(i);a=np.delete(a,q)
        V-=np.outer(V[:,i],V[i])/V[i,i]
    return np.array(sel)

class Attention(Fusion):
    def __init__(self):
        super().__init__();self.raw=np.zeros(16);self.square=np.zeros((16,16))
    def snapshot(self):
        m=self.total[0]/self.n;u=self.raw/self.n
        C=self.S[0]-self.n*np.outer(m,m)+.5*np.eye(16)
        R=self.square-self.n*np.outer(u,u)+.5*np.eye(16)
        H=self.err+.5*np.eye(3)
        w=np.linalg.solve(H,np.ones((16,3,1)))[...,0]
        return m,u,C,R,w/w.sum(1,keepdims=True)
    def observe(self,votes,X,Y,ix):
        self.raw+=Y.sum(0);self.square+=Y.T@Y
        return self.decide(votes,X,Y,ix)
    def ask(self,v,q,y,state):
        m,u,C,R,w=state;goal=q[:4];a=q[8:]
        s=choose(R,goal,a)
        choices=[choose(C,goal,a),choose(C,q[4:8],a),choose(C,None,a),a[:4],s,s]
        base=m+(v*w).sum(1);pred=[]
        for j,i in enumerate(choices):
            b,V=(u,R) if j==5 else (base,C)
            values=y[i]
            pred.append((b[goal]+V[goal][:,i]@np.linalg.solve(V[i][:,i],values-b[i])).clip(0,1))
        return np.stack(choices),np.stack(pred),base
