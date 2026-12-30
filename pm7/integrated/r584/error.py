import numpy as np
from pm7.integrated.r581.expect import solve,fit,basis,with_bias
def error(x,R):
    X=with_bias(x[:,:56]);y=x[:,56:]
    G=X[:96].T@X[:96];H=X[:96].T@y[:96]
    prev=None;res=np.zeros((1024,140));code=np.zeros((1024,8))
    queue=np.zeros((64,3,13,140));risk=[]
    for t in range(96,len(x),32):
        ids=np.arange(t,t+32);W=solve(G,H)
        L=(X[ids]@W).clip(0,1)
        P=basis(W[:-1])
        if prev is not None:
            u,_,v=np.linalg.svd(P.T@prev);P=P@u@v
        prev=P
        code[ids%1024]=y[ids]@P
        if t>=160:
            for j in range(1,13):
                past=np.arange(max(96,t-512-j),t-j)
                target=res[(past+j)%1024]
                src=np.arange(t-1,t+31)
                for m,(z,c) in enumerate([(code[past%1024],code[src%1024]),(y[past]@R,y[src]@R),(y[past],y[src])]):
                    queue[(src+j)%64,m,j]=with_bias(c)@fit(with_bias(z),target)
        b=queue[ids%64]
        a=np.mean(risk,0) if risk else np.zeros((3,13))
        j=a.argmin(1);f=1+a[0,1:].argmin() if risk else 0
        chosen=b[:,np.arange(3),j]
        out=np.stack([chosen[:,0],b[:,0,0],chosen[:,1],chosen[:,2],queue[(ids-1)%64,0,j[0]],b[:,0,f]],1)
        yield t,(L[:,None]+out).clip(0,1),np.r_[j,f],a,code[(ids[:,None]-np.arange(1,14))%1024]
        if t>=192:
            loss=np.mean(((L[:,None,None]+b).clip(0,1)-y[ids,None,None])**2,(0,3))
            risk=(risk+[loss])[-6:]
        res[ids%1024]=y[ids]-L
        G+=X[ids].T@X[ids];H+=X[ids].T@y[ids]
