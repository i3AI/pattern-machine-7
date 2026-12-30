import numpy as np
def patches(v):
    return np.stack([np.roll(v,(i,j),axis=(-2,-1)) for i in (-1,0,1) for j in (-1,0,1)],-1).reshape(len(v),-1,9)
def window(err):
    a=err.reshape(28,28,-1)
    for axis in (0,1):
        idx=np.arange(-4,31)%28
        s=a.take(idx,axis=axis).cumsum(axis)
        a=s.take(np.arange(7,35),axis=axis)-s.take(np.arange(28),axis=axis)
    return a.reshape(784,-1)
def choose(x,a,y,maps):
    err=(a@maps-y[:,None])**2
    # Round below measurement precision to preserve mathematical ties.
    j=window(err).round(11).argmin(1)
    return np.sum(x*maps.T[j],axis=1),x@maps[:,err.sum(0).round(11).argmin()],j
def predict(frames):
    X=patches(frames);Y=frames.reshape(len(frames),-1)
    left=X[:-1].transpose(0,2,1)
    W=np.linalg.solve(left@X[:-1]+np.eye(9),left@Y[1:,:,None])[:,:,0]
    out=np.broadcast_to(Y[:-1,None],(len(Y)-1,6,784)).copy()
    ids=np.full((len(out),784),-1,int)
    for t in range(1,len(out)):
        x=X[t];a=X[t-1];y=Y[t]
        out[t,2]=x@W[t-1];out[t,4]=choose(x,a,y,np.eye(9))[0]
        start=max(0,t-33);stop=t-1
        if stop<=start:continue
        local,whole,j=choose(x,a,y,W[start:stop].T)
        out[t,0]=local;out[t,1]=whole;ids[t]=j+start
        first=max(start,t//192*192)
        if first==start:out[t,5]=local
        elif first<stop:out[t,5]=choose(x,a,y,W[first:stop].T)[0]
    return np.clip(out,0,1),W,ids
