import numpy as np
def ridge(x,y):return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
def inputs(x,c):return np.concatenate([x,(x[:,:,None]*c[:,None,:]).reshape(len(x),32)],1)
def project(x,y):
    w=ridge(x,y)
    return np.linalg.eigh(w@w.T)[1][:,-4:]
def forecast(z,tags,R):
    x=z[:-1];y=z[1:];n=len(x)
    d=(x[...,None]*y[:,:,None,:]).reshape(n,8,64)
    l=sum(np.roll(d,i,0) for i in range(1,5))/4
    h=np.concatenate([np.roll(x,i,0) for i in range(4)],2)
    for t in range(64,n,64):
        a=l[4:t].reshape(-1,64);b=h[4:t].reshape(-1,32)
        P=project(a,d[4:t].reshape(-1,64))
        U=project(b,y[4:t].reshape(-1,8))
        Q=np.linalg.eigh(a.T@a)[1][:,-4:]
        if t<128:continue
        left=max(4,t-512);g=slice(left,t+64)
        m=l[g]@P;X=x[g].reshape(-1,8);N=(t-left)*8;Y=y[left:t].reshape(-1,8)
        ctx=np.stack([m,np.broadcast_to(m.mean(1,keepdims=True),m.shape),np.roll(m,-1,1),l[g]@R,l[g]@Q,h[g]@U])
        out=[]
        for v in ctx:
            f=inputs(X,v.reshape(-1,4));out.append(f[N:]@ridge(f[:N],Y))
        out.append(X[N:]@ridge(X[:N],Y))
        M=[]
        for i in range(3):
            mask=tags[:t]==i;M.append(ridge(x[:t][mask],y[:t][mask]))
        out.append(np.einsum('bi,bij->bj',X[N:],np.array(M)[tags[t:t+64].flatten()]))
        yield np.stack(out,1).reshape(64,8,8,8).transpose(0,2,1,3),ctx[:,-64:].transpose(1,0,2,3)
