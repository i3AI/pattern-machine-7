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

def step(f,x,q,name):
    m,u,C,R,w=f.snapshot()
    partial=np.arange(3,64,8)
    # These queries depend only on complete ticks since the previous partial input.
    visible=x.copy();visible[partial]=0
    v,_=evaluate(f,visible)
    before=(v[::2]*w).sum(2)+m
    actions=[];pred=[]
    B=f.actor.sites[0].B[16:32]
    L=np.column_stack([np.eye(16),B])
    joint=L.T@C@L
    for i,(t,h,b) in enumerate(zip(partial,q[::2],before)):
        a=h[8:]
        if name=='Random':g=a[:4]
        elif name=='Now':g=choose(C,h[:4],a)
        else:g=choose(joint,(h[4:8] if name=='Other' else h[:4])+16,a)
        values=x[t,g]
        estimate=(b+C[:,g]@np.linalg.solve(C[g][:,g],values-b[g])).clip(0,1)
        pred.append(estimate[h[:4]]);actions.append(g)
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
    return np.array(actions),np.array(pred),prior[1::2],out[0][partial],visible[partial],np.vstack([C,B]),prior

