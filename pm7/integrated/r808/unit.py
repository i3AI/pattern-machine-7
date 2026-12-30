from pm7.integrated.r807.unit import *

class Corrections:
    def __init__(self,d):
        self.C=np.zeros((4,d,d));self.D=np.zeros((4,d,4))
        self.W=self.D.copy();self.gain=np.zeros((4,4));self.n=0
    def pick(self,t,pooled=False):
        score=self.gain.sum(1) if pooled else self.gain[:,t].copy()
        score[t]=-np.inf
        return score.argmax()
    def apply(self,s,t,innovation,h):
        return innovation*(h@self.W[s,:,t])
    def observe(self,e,h):
        X=e[:,None]*h
        delta=np.einsum('ij,ijk->ik',X,self.W)
        self.gain+=(2*e-delta)*delta*(1-np.eye(4))
        self.C+=X[:,:,None]*X[:,None,:]
        self.D+=X[:,:,None]*e
        self.n+=1
        if self.n%32==0:
            self.W=np.linalg.solve(self.C+.05*self.n*np.eye(len(h)),self.D)

class Feedback:
    def __init__(self,b):
        self.b=b;self.op=Corrections(16);self.linear=Corrections(1)
    def choose(self,t,r):
        options=np.delete(np.arange(4),t)
        s=self.op.pick(t)
        return np.array([s,-1,r.choice(options),options[0],self.op.pick(t,True),self.linear.pick(t),r.choice(options[options!=s])])
    def infer(self,t,s,v,p,q,index,reading):
        if index==1:return p[t],0.
        j=s[index]
        e=self.b.message(1,*reading)[j]-p[j]
        if index==5:d=self.linear.apply(j,t,e,np.ones(1))
        else:d=self.op.apply(s[0] if index==6 else j,t,e,np.outer(v,v).flatten())
        return p[t]+d,e
    def decide(self,t,s,v,p,q,read):
        pairs=np.array([self.infer(t,s,v,p,q,i,read(j) if j>=0 else None) for i,j in enumerate(s)])
        M=self.b.mean[1,t]+(pairs[:,:1]*self.b.std[1,t])*self.b.basis[1,t]
        return q@M.reshape(-1,4,4),pairs
    def update(self,v,p,x,y):
        e=self.b.message(1,x,y)-p
        self.op.observe(e,np.outer(v,v).flatten())
        self.linear.observe(e,np.ones(1))
