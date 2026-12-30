import numpy as np
from pm7.integrated.r524.spatial import patches,choose
def add(bank,candidate,moments):
    v=np.vstack([bank,candidate])
    if len(v)<=16:return v
    a=np.column_stack([v,-np.ones(len(v))])
    losses=(moments@(a[:,:,None]*a[:,None,:]).reshape(17,-1).T)/49
    rank=np.argsort(losses,axis=1,kind='stable')
    gap=losses[np.arange(len(rank)),rank[:,1]]-losses.min(1)
    credit=np.bincount(rank[:,0],weights=gap,minlength=17)
    return np.delete(v,16-np.argmin(credit[::-1]),axis=0)
def split(x):
    return x.reshape(4,7,4,7,-1).transpose(0,2,1,3,4).reshape(16,49,-1)
def stream(frames,k):
    r=np.random.default_rng([525,k,1])
    X=patches(frames);Y=frames.reshape(-1,784)
    keep,random,whole=[np.empty((0,9)) for _ in range(3)]
    hist=[];frozen=[];count=0
    for t in range(1,len(X)-1):
        a=X[t-1];b=Y[t];x=X[t]
        Z=split(np.column_stack([a,b]));G=Z.transpose(0,2,1)@Z
        W=np.linalg.solve(G[:,:9,:9]+np.eye(9),G[:,:9,9:])
        valid=np.flatnonzero(G[:,:9,:9].trace(axis1=1,axis2=2)>0)
        if len(valid):
            j=r.choice(valid);count+=1
            hist.append(G[j].flatten());hist=hist[-128:]
            moments=np.array(hist);v=W[j,:,0]
            keep=add(keep,v,moments)
            whole=add(whole,np.linalg.solve(a.T@a+np.eye(9),a.T@b),moments)
            if count<=16:random=np.vstack([random,v])
            else:
                q=r.integers(count)
                if q<16:random[q]=v
        banks=np.stack([keep,random,whole])
        if t in (143,575):frozen.append(banks.copy())
        if t<576 or not 1<=t%24<=22:continue
        allbanks=np.stack([*frozen,banks])
        current=(split(x)@W).reshape(4,4,7,7).transpose(0,2,1,3).reshape(-1)
        fixed=[current,b,choose(x,a,b,np.eye(9))[0]]
        out=np.array([[choose(x,a,b,m.T)[0] for m in models]+fixed for models in allbanks])
        yield t,np.clip(out,0,1),allbanks,W[:,:,0]
