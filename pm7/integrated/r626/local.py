import numpy as np
sides=[(-1,0),(0,1),(1,0),(0,-1)]
corners=[(-1,-1),(-1,1),(1,1),(1,-1)]
def inputs(y,t):
    return y[t-3:t+1].reshape(2,2,7,2,2,7,2,2).transpose(2,5,0,3,6,1,4,7).reshape(49,64)
def targets(y,t,size,dirs):
    m=28//size
    a=y[t].reshape(m,size,m,size).mean((1,3))
    return np.stack([np.roll(a,(-i,-j),(0,1)) for i,j in dirs],-1)
def low(y,t):
    return np.stack([targets(y,k,2,sides) for k in (t-1,t+1)]).reshape(2,7,2,7,2,4).transpose(1,3,0,2,4,5).reshape(-1,4)
def learn(G,H,V,variance=False):
    S=V.T@G@V
    if variance:return V@np.linalg.eigh(S)[1][:,-2:]
    L=np.linalg.cholesky(S+np.eye(len(S)))
    U=np.linalg.svd(np.linalg.solve(L,V.T@H),full_matrices=False)[0]
    return np.linalg.qr(V@np.linalg.solve(L.T,U[:,:2]))[0]
def codes(A,B,C,D):
    a=learn(A,B,np.eye(8));b=learn(A,B,np.eye(8),True)
    return [learn(C,D,np.kron(np.eye(8),a)),learn(C,D,np.eye(64)),learn(C,D,np.kron(np.eye(8),b),True),np.kron(np.eye(2),np.ones((32,1))/32),np.eye(64),np.empty((64,0))],a,b
def readout(V,G,H):
    T=np.zeros((65,1+V.shape[1]));T[-1,-1]=1;T[:-1,:-1]=V
    return T@np.linalg.solve(T.T@G@T+np.eye(T.shape[1]),T.T@H)
def stream(y):
    A=np.zeros((8,8));B=np.zeros((8,4));C=np.zeros((64,64));D=np.zeros((64,4))
    G=np.zeros((65,65));H=np.zeros((65,4))
    for t in range(7,len(y),4):
        x=inputs(y,t-4);z=x.reshape(-1,8)
        A+=z.T@z;B+=z.T@low(y,t-4)
        C+=x.T@x;D+=x.T@targets(y,t-2,4,sides).reshape(49,4)
        if t>=11:
            r=np.column_stack([inputs(y,t-8),np.ones(49)])
            G+=r.T@r;H+=r.T@targets(y,t-3,4,corners).reshape(49,4)
        V,a,b=codes(A,B,C,D)
        X=inputs(y,t)
        W=np.stack([readout(v,G,H) for v in V])
        pred=np.column_stack([X,np.ones(49)])@W
        yield t,pred,X,V,a,b,W
