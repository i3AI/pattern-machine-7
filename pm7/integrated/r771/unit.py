import numpy as np
from pm7.integrated.r768.unit import Attention,choose

def evaluate(f,x,keep=None):
    s=x;out=[]
    for j,l in enumerate(f.actor.sites):
        d=2**j
        X=np.column_stack([np.vstack([f.actor.last,x[:-1]]),x]) if not j else s.reshape(-1,32)
        X=np.column_stack([X,np.ones(len(X))])
        m=X[:,16:32];s=(m-l.mu)@l.U@l.U.T+l.mu
        p=(X@l.B).clip(0,1);out.append(p)
        if keep is not None:
            ok=keep[d-1::d]
            A=np.vstack([l.pending,X[:-1]])[ok];Y=x[d-1::d][ok]
            l.pending=X[-1].copy()
            l.G+=A.T@A;l.C+=A.T@Y;l.Y+=Y.T@Y
            l.B=np.linalg.solve(l.G+.5*np.eye(33),l.C)
            n=l.G[-1,-1];l.mu=l.C[-1]/n
            H=l.G-np.outer(l.G[-1],l.G[-1])/n
            S=l.B.T@H@l.B
            l.U=np.linalg.eigh((S+S.T)*.5)[1][:,-4:]
    v=np.stack([np.vstack([f.last[j],p])[np.arange(3,64,4)//2**j] for j,p in enumerate(out)],2)
    return v,out

def step(f,x,order,name):
    m,u,C,R,w=f.snapshot()
    partial=np.arange(3,64,8)
    # These queries depend only on complete ticks since the previous partial input.
    visible=x.copy();visible[partial]=0
    v,_=evaluate(f,visible)
    before=(v[::2]*w).sum(2)+m
    actions=[];pred=[]
    M=[];U=np.eye(16)
    for site in f.actor.sites:
        M.append(U@site.B[16:32])
        U=U@site.U@site.U.T
    M=np.column_stack(M)
    for i,(t,b) in enumerate(zip(partial,before)):
        if name=='Random':g=order[i,:4]
        elif name=='Cover':g=np.arange(4)+4*(i%4)
        else:
            D=C.copy();g=[]
            for _ in range(4):
                score=np.diag(D).copy() if name=='Uncertain' else ((D@(M if name=='Across' else M[:,:16]))**2).sum(1)/np.maximum(1e-12,np.diag(D))
                score[g]=-np.inf
                a=score.argmax();g.append(a)
                D-=np.outer(D[:,a],D[a])/D[a,a]
            g=np.array(g)
        values=x[t,g]
        estimate=(b+C[:,g]@np.linalg.solve(C[g][:,g],values-b[g])).clip(0,1)
        pred.append(estimate);actions.append(g)
        visible[t]=estimate;visible[t,g]=values
    keep=np.ones(64,bool)
    if name=='Told':visible=x.copy()
    else:keep[partial]=False
    v2,out=evaluate(f,visible,None if name=='Frozen' else keep)
    assert np.allclose(v2[::2],v[::2])
    f.actor.last=visible[-1].copy();f.last=[a[-1] for a in out]
    prior=(v2*w).sum(2)
    if name!='Frozen':
        ok=keep[3::4];Y=visible[3::4][ok]
        f.raw+=Y.sum(0);f.square+=Y.T@Y
        delta=v2[ok]-Y[:,:,None]
        f.err+=np.einsum('nik,nil->ikl',delta,delta)
        e=Y-prior[ok];f.S[0]+=e.T@e;f.total[0]+=e.sum(0);f.n+=len(Y)
    forecasts=np.stack([p[partial//(2**j)] for j,p in enumerate(out)],1)
    return np.array(actions),forecasts,visible[partial],np.column_stack([C,M])[None],prior

