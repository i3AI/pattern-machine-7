import numpy as np
def mappings(C,R):
    W=np.zeros((4,8,8,8,8));P=[]
    for i in range(8):
        a=slice(i*8,i*8+8);B=C[a,a];L=np.linalg.cholesky(B)
        j=((i+np.arange(1,4))%8)[:,None]*8+np.arange(8)
        U=np.linalg.svd(np.linalg.solve(L,C[a][:,j.ravel()]),full_matrices=False)[0]
        codes=[np.linalg.solve(L.T,U[:,:2]),np.linalg.eigh(B)[1][:,-2:],R[i],np.eye(8)]
        P.append(codes[:3])
        for k,V in enumerate(codes):
            W[k,i]=(V@np.linalg.solve(V.T@B@V,V.T@C[a])).reshape(8,8,8)
    return W,np.array(P)
def message(z,base,m,k):
    rng=np.random.default_rng([619,k])
    R=np.stack([np.linalg.qr(rng.normal(size=(8,2)))[0] for _ in range(8)])
    C=np.eye(64);x=z[1:]-base;idx=np.arange(8)
    d=(idx[None]-idx[:,None])%8
    edge=np.stack([(d>0)&(d<4),d>=4])
    for t in range(0,len(x),128):
        w,P=mappings(C,R)
        a=x[t:t+128];v=np.zeros((len(a),8))
        np.put_along_axis(v,m[t:t+128,:4],1,axis=1)
        weights=v[:,None,:,None]*edge
        weights/=weights.sum(2,keepdims=True).clip(1)
        diff=np.einsum('tid,kidjh,tsij->tskjh',a,w,weights,optimize=True)
        y=np.repeat(base[t:t+128,None,None],2,axis=1)
        yield np.concatenate([y+diff,y],axis=2),P
        h=a.reshape(-1,64);C+=h.T@h
