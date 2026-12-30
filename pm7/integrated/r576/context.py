import numpy as np
class Ridge:
    def __init__(self,b,d,o):
        self.P=np.tile(np.eye(d)/1.1,(b,1,1))
        self.W=np.zeros((b,d,o))
    def predict(self,x):
        return (x[:,None]@self.W)[:,0]
    def update(self,x,y):
        v=(self.P@x[:,:,None])[:,:,0]
        gain=v/(1+(v*x).sum(1,keepdims=True))
        self.W+=gain[:,:,None]*(y-self.predict(x))[:,None,:]
        self.P-=gain[:,:,None]*v[:,None,:]
def network(X,R,Z,M,E,L,a,show):
    low=Ridge(1,X.shape[1],4);high=Ridge(8,24,1)
    mem=np.zeros(4);raw=mem.copy();obs=mem.copy()
    pending={};past=[mem]*8;repeat=0.
    for t,x in enumerate(X):
        if t:
            low.update(X[t-1:t],E[t-1:t])
            obs=.6*obs+.8*E[t-1]
        if t>=4:
            f=pending.pop(t-4)
            if show[t-4]:
                repeat=a[t-4]*L[t-4]
                high.update(f,np.full((8,1),repeat))
        p=low.predict(x[None])[0]
        u=np.stack([p,p,R[t],p,p,p,Z[t],R[t]])
        v=np.stack([mem,obs,raw,past.pop(0),np.zeros(4),mem,M[t],obs])
        F=np.column_stack([u,v,(u[:,:,None]*v[:,None,:]).reshape(8,16)])
        F[5,8:]=0
        out=high.predict(F)[:,0]
        pending[t]=F
        yield p,F,np.r_[out,repeat],repeat
        past.append(mem)
        mem=.6*mem+.8*p
        raw=.6*raw+.8*R[t]

