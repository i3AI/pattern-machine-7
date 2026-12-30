import numpy as np
def moments(x,a,y):
    q=np.column_stack([x,y]);w=q[None]*(a==np.arange(3)[:,None])[...,None]
    return w.transpose(0,2,1)@w
def solve(S):
    return np.linalg.solve(S[:,:,:17]+np.eye(17),S[:,:,17:])
def transform(S,F):
    D=np.zeros((18,F.shape[1]+1));D[:17,:-1]=F;D[17,-1]=1
    return D.T@S@D
def select(S):
    # Schur complement of each separate readout's regularized Gram matrix.
    R=S.reshape(-1,*S.shape[-2:]).copy()
    R+=np.diag(np.r_[np.ones(R.shape[-1]-1),0])
    ids=[]
    for j in range(7):
        gain=(R[:,:-1,-1]**2/R.diagonal(axis1=1,axis2=2)[:,:-1].clip(1e-9)).sum(0)
        gain[ids]=-1
        i=0 if j==0 else int(gain.argmax())
        ids.append(i)
        z=R[:,:,i].copy()
        R-=z[:,:,None]*z[:,None,:]/z[:,i,None,None]
    return np.array(ids)
def reader(S,F):
    q=transform(S,F)
    return np.linalg.solve(q[...,:-1,:-1]+np.eye(F.shape[1]),q[...,:-1,-1:])
class Unit:
    def __init__(self):
        self.sensor=np.zeros((3,17,33));self.data=[np.empty((0,19)) for _ in range(2)]
        self.frozen=None;self.surprise=np.zeros(48)
    def fit(self,r):
        I=np.eye(17);W=solve(self.sensor);self.W=W
        C=np.column_stack([I[:,0],W.transpose(1,0,2).reshape(17,48)])
        S=np.stack([moments(z[:,:17],z[:,17],z[:,18]) for z in self.data])
        q=transform(S,C)
        allids=select(q);now=select(q[r])
        if r==1 and self.frozen is None:self.frozen=allids.copy()
        surprise=np.r_[0,1+np.argsort(-self.surprise,kind='stable')[:6]]
        raw=select(S)
        flat=np.column_stack([I[:,0],np.linalg.solve(S[...,:17,:17]+I,S[...,:17,17:])[...,0].reshape(6,17).T])
        ids=np.stack([allids,now,self.frozen if self.frozen is not None else allids,surprise])
        fs=[*(C[:,j] for j in ids),I[:,:7],I[:,raw],flat,I]
        H=[reader(S,f) for f in fs]
        return ids,raw,fs,H
    def add(self,x,a,future,y,r):
        target=future
        self.surprise=(((x@self.W-target[None])**2*(a==np.arange(3)[:,None])[:,:,None]).sum(1)/np.maximum(1,np.bincount(a,minlength=3))[:,None]).ravel()
        z=np.column_stack([x,future]);b=z[None]*(a==np.arange(3)[:,None])[...,None]
        self.sensor+=(b.transpose(0,2,1)@b)[:,:17]
        self.data[r]=np.vstack([self.data[r],np.column_stack([x,a,y])])[-512:]
def predict(x,fs,H):
    return np.stack([(x@f@w).squeeze(-1).transpose(2,0,1) for f,w in zip(fs,H)],1)

