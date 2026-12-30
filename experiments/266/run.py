from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
L=32768;N=L+8192+4
def stream(rng,P):
    n=len(P);cdf=P.cumsum(2);a=rng.integers(2,size=N,dtype=np.int32)
    X=np.empty(N+1,np.int32);X[0]=rng.integers(n)
    for t,u in enumerate(rng.random(N)):X[t+1]=cdf[X[t],a[t]].searchsorted(u)
    values=rng.random((N+1,n));values[np.arange(N+1),X]=-1
    obs=rng.permuted(values.argsort(1)[:,:4],axis=1).astype(np.int32)
    return a,X,np.ascontiguousarray(obs)
def run(seed,j,T,fun):
    rng=np.random.default_rng([seed,j]);n=len(T);s=rng.permutation(n);P=np.ascontiguousarray(T[s][:,:,s])
    lib=runpy.run_path(str(here.parent/'257/run.py'))
    fit=lib['fit'];assign=lib['assign'];d2=lib['d2']
    a,X,o=stream(rng,P);M=4096;I=np.arange(L+M,L+2*M);J=np.arange(M)
    Y=rng.random((n,32));real=P@np.linalg.matrix_power(P.mean(1),3)
    true=real[X[I]]@Y;best=true.max(1);d=3/(n-1)
    A=np.eye(n)[o[:L+1]].sum(1);A=(A-d)/(1-d)
    moment=np.stack([A[:-1][a[:L]==k].T@A[1:][a[:L]==k] for k in range(2)],1)
    models={};beliefs={}
    for mode,key in [(8,'smooth'),(3,'moment'),(4,'clean')]:
        C=np.full_like(P,1/n)
        if key=='moment':C+=np.maximum(moment,0)
        if key=='clean':np.add.at(C,(X[:L],a[:L],X[1:L+1]),1)
        b=np.zeros((N+1,4));l=np.zeros(L)
        assert fun(n,L,N,mode,*[x.ctypes.data for x in (o,a,X,C,b,l)])==0
        assert np.allclose(b.sum(1),1)
        B=C/C.sum(2,keepdims=True);beliefs[key]=b[I[:3]]
        D=B@np.linalg.matrix_power(B.mean(1),3)
        op=np.concatenate([B,D],axis=1).reshape(n,-1);t=np.arange(L,L+2*M)
        V=(b[t,None,:]@op[o[t]]).reshape(2*M,4,n)
        U=V[:M];Z=V[M:]
        def score(name,u,v,codes=None):
            assert np.allclose(u.sum(2),1) and np.allclose(v.sum(2),1)
            values=v@Y;act=values.argmax(1);gap=best-true[J[:,None],act,np.arange(32)]
            def loss(q,h):
                p=q[J,a[I]]
                return ((p*p).sum(1)+1-2*p[J,X[I+h]]).mean()
            models[key+name]=dict(early=loss(u,1),loss=loss(v,4),regret=gap.mean(),error1=((u-P[X[I]])**2).sum(2).mean(),error4=((v-real[X[I]])**2).sum(2).mean(),values=values[:3,:,0],one=u[:3],four=v[:3],codes=codes[:3] if codes is not None else None)
        score('Full',Z[:,:2],Z[:,2:])
        S=lib['countcenters'](U[:,:2],U[:,2:]);H=S.reshape(8,-1)
        W=op@H.T;ix=((H**2).sum(1)-2*(b[I,None,:]@W[o[I]])[:,0]).argmin(1)
        dist=d2(Z.reshape(M,-1),H)
        assert (dist[J,ix]-dist.min(1)).max()<=1e-10
        score('Shared',S[ix,:2],S[ix,2:],ix)
        F,_=fit(U,8);z=assign(Z,F);score('Flexible',F[z,:2],F[z,2:],z)
        short,_=fit(U[:,:2],8);long,_=fit(U[:,2:],4)
        g=assign(Z[:,:2],short);h=assign(Z[:,2:],long)
        score('Separate',short[g],long[h],np.column_stack([g,h]))
    e=I[:3]
    out=dict(models=models,beliefs=beliefs,obs=o[e],a=a[e],state=X[e],next=X[e+1],later=X[e+4],goal=Y[:,0],true=true[:3,:,0])
    for key in ['moment','smooth','clean']:
        m=models[key+'Shared']
        checks=[m[v]<=models[ref][v]+tol for ref,lim in [('cleanShared',[.02,.005,.002]),(key+'Separate',[.01,.005,.002])] for v,tol in zip(['early','loss','regret'],lim)]
        out[key]=dict(checks=checks,passed=all(checks),gain=bool(m['regret']+.005<=models[key+'Flexible']['regret']))
    return out
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        lib=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here.parent/'265/filter.cpp'),'-o',str(lib)],check=True)
        fun=ct.CDLL(str(lib)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(16600,16620)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
