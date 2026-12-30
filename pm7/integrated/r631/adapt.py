import numpy as np
class Adam:
    def __init__(self,w):
        self.w=w.copy();self.m=0.;self.v=0.;self.t=0
    def update(self,g):
        self.t+=1;self.m=.9*self.m+.1*g;self.v=.999*self.v+.001*g**2
        self.w-=.01*(self.m/(1-.9**self.t))/(np.sqrt(self.v/(1-.999**self.t))+1e-8)
def fit(X,y,b,B):
    G=X.T@X/len(y);h=X.T@y/len(y)
    M=B.T@G@B+.002*np.eye(B.shape[1])
    z=np.linalg.solve(M,B.T@(h-G@b))
    return b+B@z,z,(G,h,M)
def grad(v,b,B,z,state):
    G,h,M=state;u=np.linalg.solve(M,B.T@v)
    db=v-G@(B@u)
    return db,np.outer(db,z)+np.outer(h-G@(b+B@z),u)
class Learner:
    def __init__(self,B,P):
        self.b=Adam(np.zeros(9));self.B=Adam(B);self.initial=B
        self.random=Adam(np.zeros(9));self.local=Adam(np.zeros(9));self.P=P
        self.add=[(Adam(np.zeros(9)),Adam(np.zeros((196,4)))) for _ in range(2)]
    def issue(self,X,y,Q,other):
        b,B=self.b.w,self.B.w
        w,z,s=fit(X,y,b,B)
        bad,zz,_=fit(X,other,b,B)
        f,a,_=fit(X,y,*getattr(self,'snapshot',(b,B)))
        r,c,t=fit(X,y,self.random.w,self.initial)
        full=fit(X,y,np.zeros(9),np.eye(9))[0]
        values=[Q@v for v in [w,bad,f,r,self.local.w]]
        codes=[self.P.T@(y-X@self.add[0][0].w),z]
        for (bias,D),m in zip(self.add,codes):values.append(Q@bias.w+D.w@m)
        pred=np.stack([*values,Q@full])
        self.cache=X,Q,z,s,c,t,codes,pred
        return pred,np.stack([z,zz,a,c,codes[0]]),np.stack([w,bad,f,r,self.local.w,full])
    def update(self,answer):
        X,Q,z,s,c,t,codes,pred=self.cache
        e=(pred-answer)/len(answer)
        db,dB=grad(Q.T@e[0],self.b.w,self.B.w,z,s)
        self.b.update(db);self.B.update(dB)
        self.random.update(grad(Q.T@e[3],self.random.w,self.initial,c,t)[0])
        self.local.update(Q.T@e[4])
        for j,((b,D),m) in enumerate(zip(self.add,codes)):
            u=e[5+j];g=Q.T@u
            if j==0:g-=X.T@(self.P@(D.w.T@u))
            b.update(g);D.update(np.outer(u,m))
        if self.b.t==768:self.snapshot=self.b.w.copy(),self.B.w.copy()
