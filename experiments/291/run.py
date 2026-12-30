from pathlib import Path
import numpy as np,runpy,json,itertools
here=Path(__file__).resolve().parent
worlds=runpy.run_path(str(here.parent/'290/run.py'))['worlds']
def run(seed,w,P):
    rng=np.random.default_rng([seed,w]);n=len(P);sensor=rng.permutation(n)%4;S=np.eye(4)[sensor]
    assert np.allclose(P.mean(1).sum(0),1)
    first=np.zeros((4,2,4,2,4));hs=[];post=[]
    for i,c,j in itertools.product(range(4),range(2),range(4)):
        v=(S[:,i]@P[:,c])*S[:,j]
        if v.sum()>0:first[i,c,j]=np.einsum('s,sbt,tk->bk',v/v.sum(),P,S)
        for d,k in itertools.product(range(2),range(4)):
            u=(v@P[:,d])*S[:,k]
            if u.sum()>0:hs.append([i,c,j,d,k]);post.append(u/(n*4))
    H=np.array(hs);post=np.array(post);mass=post.sum(1);assert abs(mass.sum()-1)<1e-12
    pi=post/mass[:,None];i,c,j,d,k=H.T
    f=first[i,c,j];g=first[j,d,k]
    Z=np.column_stack((d,f.reshape(len(H),8),g.reshape(len(H),8)))
    def ids(l):return np.unique(Z.round(l),axis=0,return_inverse=True)[1]
    groups=ids(11);assert np.array_equal(np.equal.outer(groups,groups),np.equal.outer(ids(9),ids(9)))
    A=np.eye(max(groups)+1)[groups];avg=(A.T*mass)/(A.T@mass)[:,None]
    def pool(x):return (avg@x.reshape(len(H),-1))[groups].reshape(x.shape)
    D=np.stack([pi@P[:,a]@P[:,b]@S for a in range(2) for b in range(2)],1).reshape(-1,2,2,4)
    matched=pool(D);wide=np.zeros_like(D);chain=np.zeros_like(D);ret=np.zeros_like(D);raw=np.zeros_like(D)
    for a,y in itertools.product(range(2),range(4)):
        B=(pi@P[:,a])*S[:,y];prob=B.sum(1)[:,None,None]
        forecast=first[k,a,y]
        wide[:,a]+=prob*forecast
        chain[:,a]+=g[:,a,y,None,None]*forecast
        for keep,out,weight in [(B,raw,prob),(pool(B),ret,pool(prob))]:
            future=np.einsum('hs,sbt,tk->hbk',keep,P,S)
            out[:,a]+=weight*future/np.maximum(keep.sum(1)[:,None,None],1e-90)
    repeat=pool(wide)
    assert np.max(abs(raw-D))<1e-10 and np.max(abs(ret-matched))<1e-10
    def error(x,y):return mass@((x-y)**2).sum(-1).mean((1,2))
    gap=error(repeat,matched);lost=error(matched,D)
    assert abs(error(repeat,D)-gap-lost)<1e-10
    pay=rng.random((64,4))
    V=D@pay.T;best=V.max(1)
    ix=np.argmax(((repeat-matched)**2).sum((1,2,3)))
    out={}
    for name,q in dict(direct=D,matched=matched,chain=chain,wide=wide,repeat=repeat,retained=ret).items():
        assert np.max(np.abs(q.sum(-1)-1))<1e-10
        val=q@pay.T;choice=val.argmax(1)
        regret=best-np.take_along_axis(V,choice[:,None],axis=1)[:,0]
        out[name]=dict(loss=error(q,D),regret=mass@regret.mean((1,2)),pred=q[ix])
    return dict(models=out,inputs=lost,target=gap,dominant=gap>max(lost,.001),histories=len(H),groups=len(avg),history=H[ix],first=f[ix],second=g[ix],weight=mass[ix],pay=pay[0],check=float(np.max(abs(ret-matched))))
if __name__=='__main__':
    rows=[dict(seed=i,**{name:run(i,w,P) for w,(name,P,g) in enumerate(worlds)}) for i in range(29000,29020)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
