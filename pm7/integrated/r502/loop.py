import numpy as np
from pm7.integrated.r492.local import solve

def support(loss):
    v=(1e-8+loss)**-8
    return v/v.sum()

def run_stream(x,times):
    W=np.stack([solve(x[t:t+64],x[t+1:t+65]) for t in range(0,512,64)])
    G=np.eye(9);C=np.zeros((9,72))
    old=np.r_[1.,np.zeros(8)];mean=np.ones(8)/8
    loss=np.ones(8);track=np.ones(2)
    start=512
    for i,t in enumerate(times):
        v=x[start:t+1]
        errs=((np.einsum('kij,tj->tki',W,v[:-1])-v[1:,None])**2).mean(2)
        decay=(15/16)**np.arange(len(errs)-1,-1,-1)
        loss=loss*(15/16)**len(errs)+decay@errs/16
        now=support(loss)
        f=np.r_[1.,8*now]
        reg=np.linalg.solve(G,C)
        def weights(z):
            p=np.maximum(z@reg[:,:8],0)
            return p/p.sum() if p.sum()>0 else np.ones(8)/8
        slow=weights(f)
        mix=np.stack([slow,now,np.ones(8)/8,mean,weights(old)])
        start=t+128
        fast=W@x[start]
        pred=mix@fast
        flat=(f@reg[:,8:]).reshape(8,8)@x[start]
        trust=1/(1+((track[0]+1e-8)/(track[1]+1e-8))**4)
        out=np.vstack([pred,flat,trust*pred[0]+(1-trust)*pred[3]])
        target=x[start+1]
        cost=((out-target)**2).mean(1)
        track+=(cost[[0,3]]-track)/8
        segment=x[start:start+17]
        errors=((np.einsum('kij,tj->tki',W,segment[:-1])-segment[1:,None])**2).mean((0,2))
        truth=support(errors)
        mat=segment[1:].T@segment[:-1]/16
        G+=np.outer(f,f)
        C+=np.outer(f,np.r_[8*truth,mat.ravel()])
        mean=mean+(truth-mean)/(i+1)
        old=f
        yield dict(t=int(t),before=x[t],x=x[start],fast=fast,weights=mix,teacher=truth,mat=mat,
                   target=target,out=out,cost=cost,trust=trust)
