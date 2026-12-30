from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
L=32768;N=L+4096
def stream(rng,P):
    n=len(P);cdf=P.cumsum(2);a=rng.integers(2,size=N,dtype=np.int32)
    X=np.empty(N+1,np.int32);X[0]=rng.integers(n)
    for t,u in enumerate(rng.random(N)):X[t+1]=cdf[X[t],a[t]].searchsorted(u)
    values=rng.random((N+1,n));values[np.arange(N+1),X]=-1
    obs=rng.permuted(values.argsort(1)[:,:4],axis=1).astype(np.int32)
    return a,X,np.ascontiguousarray(obs)
def run(seed,j,T,fun):
    rng=np.random.default_rng([seed,j]);n=len(T);s=rng.permutation(n);P=np.ascontiguousarray(T[s][:,:,s])
    a,X,o=stream(rng,P);I=np.arange(L,N);J=np.arange(len(I))
    Y=np.array([rng.permutation(n)<n//2 for _ in range(32)]).T.astype(float)
    true=P[X[I]]@Y;best=true.max(1);d=3/(n-1)
    A=((np.eye(n)[o[:L+1]].sum(1)-d)/(1-d))
    moment=np.stack([A[:-1][a[:L]==k].T@A[1:][a[:L]==k] for k in range(2)],1)
    results={}
    for mode,k in enumerate(['soft','hard','pairs','moment','clean','known','uniform','wait','smooth']):
        C=np.full_like(P,1/n)
        if k=='moment':C+=np.maximum(moment,0)
        if k=='clean':np.add.at(C,(X[:L],a[:L],X[1:L+1]),1)
        if k=='known':C=P.copy()
        b=np.zeros((N+1,4));l=np.zeros(L)
        missing=fun(n,L,N,mode,*[x.ctypes.data for x in (o,a,X,C,b,l)])
        assert missing==0 and np.allclose(b.sum(1),1)
        if mode<3 or mode>=7:assert np.isclose(C.sum(),L+2*n)
        B=C/C.sum(2,keepdims=True)
        v=(b[I,None,:]@B[o[I]].reshape(len(I),4,-1)).reshape(len(I),2,n)
        q=v[J,a[I]];values=v@Y;act=values.argmax(1)
        regret=best-np.take_along_axis(true,act[:,None,:],axis=1)[:,0]
        loss=(q*q).sum(1)+1-2*q[J,X[I+1]];p=q.max(1);hit=q.argmax(1)==X[I+1]
        binid=np.minimum((p*10).astype(int),9)
        cal=abs(np.bincount(binid,weights=p-hit,minlength=10)).sum()/len(I)
        results[k]=dict(loss=loss.mean(),regret=regret.mean(),current=(o[I,b[I].argmax(1)]==X[I]).mean(),cal=cal,confidence=p.mean(),accuracy=hit.mean(),practice=l.reshape(8,-1).mean(1) if mode<3 or mode>=7 else [],belief=b[I[:4]],pred=v[:4],values=values[:4,:,0],missing=missing)
    m=results['soft'];c=results['clean'];u=results['uniform']
    checks=[m['loss']<=c['loss']+.2*(u['loss']-c['loss']),m['regret']<=c['regret']+.01,m['loss']+.02<=results['hard']['loss']]
    gain=all(m['loss']+.01<=results[k]['loss'] and m['regret']+.002<=results[k]['regret'] for k in ('pairs','moment'))
    e=I[:4]
    smooth=results['smooth'];wait=results['wait'];moment=results['moment']
    if j in [1,3]:
        criteria=[smooth[v]+eps<=min(wait[v],m[v]) for v,eps in [('loss',.02),('regret',.002)]]+[smooth['loss']<=moment['loss']+.02,smooth['regret']<=moment['regret']+.01]
    else:criteria=[smooth['loss']<=m['loss']+.005,smooth['regret']<=m['regret']+.002]
    clean=bool(smooth['loss']<=c['loss']+.2*(u['loss']-c['loss']) and smooth['regret']<=c['regret']+.01 and smooth['loss']+.02<=results['hard']['loss'])
    return dict(criteria=criteria,adopt=all(criteria),cleanPass=clean,models=results,checks=checks,passed=all(checks),gain=bool(gain and all(checks)),obs=o[e],a=a[e],state=X[e],next=X[e+1],true=true[:4,:,0],goal=Y[:,0])
def verify(fun):
    rng=np.random.default_rng(817);n=11;t=120;cut=80
    o=np.array([rng.permutation(n)[:4] for _ in range(t+1)],np.int32)
    a=rng.integers(2,size=t,dtype=np.int32);x=o[:,0].copy()
    for mode in [0,7,8]:
        C=np.full((n,2,n),1/n);D=C.copy();b=np.zeros((t+1,4));loss=np.zeros(cut)
        assert fun(n,cut,t,mode,*[v.ctypes.data for v in (o,a,x,C,b,loss)])==0
        u=np.full(4,.25)
        for i in range(t):
            Q=D[o[i],a[i]];Q/=Q.sum(1,keepdims=True)
            p=u@Q;mass=Q[:,o[i+1]]*u[:,None];mass/=mass.sum()
            if i<cut:
                assert np.isclose(loss[i],1+p@p-2*p[x[i+1]])
                if mode and i:
                    if mode==8:
                        prev*=Q[:,o[i+1]].sum(1)[None,:];prev/=prev.sum()
                    D[o[i-1,:,None],a[i-1],o[i]]+=prev
                prev=mass.copy()
                if not mode or i==cut-1:D[o[i,:,None],a[i],o[i+1]]+=mass
            u=mass.sum(0);assert np.allclose(u,b[i+1])
        assert np.allclose(C,D)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        lib=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here/'filter.cpp'),'-o',str(lib)],check=True)
        fun=ct.CDLL(str(lib)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        verify(fun)
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(16500,16520)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
