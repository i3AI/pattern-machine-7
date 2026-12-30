from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
L=32768;N=L+8192+16384+4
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
    a,X,o=stream(rng,P);M=4096;R=np.arange(L+M,L+M+16380);I=np.arange(L+M+16384,L+2*M+16384);J=np.arange(M)
    Y=rng.random((n,32));real=P@np.linalg.matrix_power(P.mean(1),3)
    true=real[X[I]]@Y;best=true.max(1);d=3/(n-1)
    A=np.eye(n)[o[:L+1]].sum(1);A=(A-d)/(1-d)
    moment=np.stack([A[:-1][a[:L]==k].T@A[1:][a[:L]==k] for k in range(2)],1)
    models={};beliefs={};out={}
    for mode,key in [(8,'smooth'),(3,'moment')]:
        C=np.full_like(P,1/n)
        if key=='moment':C+=np.maximum(moment,0)
        if key=='clean':np.add.at(C,(X[:L],a[:L],X[1:L+1]),1)
        b=np.zeros((N+1,4));l=np.zeros(L)
        assert fun(n,L,N,mode,*[x.ctypes.data for x in (o,a,X,C,b,l)])==0
        assert np.allclose(b.sum(1),1)
        B=C/C.sum(2,keepdims=True);beliefs[key]=b[I[:3]]
        D=B@np.linalg.matrix_power(B.mean(1),3)
        op=np.concatenate([B,D],axis=1).reshape(n,-1);t=np.arange(L,L+M)
        V=(b[t,None,:]@op[o[t]]).reshape(M,4,n)
        U=V
        def score(name,u,v,codes=None):
            assert np.allclose(u.sum(2),1) and np.allclose(v.sum(2),1)
            values=v@Y;act=values.argmax(1);gap=best-true[J[:,None],act,np.arange(32)]
            def loss(q,h):
                p=q[J,a[I]]
                return ((p*p).sum(1)+1-2*p[J,X[I+h]]).mean()
            models[key+name]=dict(early=loss(u,1),loss=loss(v,4),regret=gap.mean(),error1=((u-P[X[I]])**2).sum(2).mean(),error4=((v-real[X[I]])**2).sum(2).mean(),values=values[:3,:,0],one=u[:3],four=v[:3],codes=codes[:3] if codes is not None else None)
        S=lib['countcenters'](U[:,:2],U[:,2:]);H=S.reshape(8,-1)
        W=op@H.T;ix=((H**2).sum(1)-2*(b[:,None,:]@W[o])[:,0]).argmin(1)
        z=ix[I];ids=2*ix[R]+a[R];cnt=np.bincount(ids,minlength=16)[:,None]
        def norm(x):return x/x.sum(1,keepdims=True)
        tables={k:[] for k in ['Teacher','Correct','Likelihood','Labels','State']}
        out[key]=dict(floor=[])
        for h,G in [(1,P),(4,real)]:
            tables['Teacher'].append(S[z,:2] if h==1 else S[z,2:])
            seq=o[R+h];idx=ids[:,None]*n+seq
            def counts(w=None):return np.bincount(idx.ravel(),weights=w,minlength=16*n).reshape(16,n)
            cor=norm(np.maximum((counts()-cnt*d)/(1-d),0)+1/n)
            prob=np.full((16,n),1/n)
            for _ in range(24):
                resp=norm(prob[ids[:,None],seq])
                prob=norm(counts(resp.ravel())+1/n)
            labels=norm(np.bincount(ids*n+X[R+h],minlength=16*n).reshape(16,n)+1/n)
            state=(np.eye(16)[ids].T@G[X[R],a[R]])
            state=np.where(cnt>0,state/np.maximum(cnt,1),1/n)
            for name,T0 in zip(['Correct','Likelihood','Labels','State'],[cor,prob,labels,state]):
                tables[name].append(T0.reshape(8,2,n)[z])
            E=np.eye(8)[z];truth=G[X[I]]
            means=((E.T@truth.reshape(M,-1))/np.maximum(E.sum(0)[:,None],1)).reshape(8,2,n)
            out[key]['floor'].append(((truth-means[z])**2).sum(2).mean())
        for name,(u,v) in tables.items():
            score(name,u,v,z)
            p=v[J,a[I]];hit=p.argmax(1)==X[I+4];conf=p.max(1)
            m=models[key+name];m['cal']=abs(np.bincount(np.minimum((conf*10).astype(int),9),weights=conf-hit)).sum()/M
            assert m['error4']+1e-10>=out[key]['floor'][1]
        t=models[key+'Teacher'];ref=models[key+'State']
        for name in ['Correct','Likelihood']:
            m=models[key+name]
            checks=[m['early']<=t['early']+.005,m['regret']<=t['regret']+.002]
            if j in [1,3]:checks.extend([m['loss']+.01<=t['loss'],m['loss']<=ref['loss']+.01])
            else:checks.append(m['loss']<=t['loss']+.005)
            out[key][name]=dict(passed=all(checks),checks=checks)
    e=I[:3]
    out.update(models=models,beliefs=beliefs,obs=o[e],a=a[e],state=X[e],next=X[e+1],later=X[e+4],goal=Y[:,0],true=true[:3,:,0])
    return out
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        lib=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here.parent/'265/filter.cpp'),'-o',str(lib)],check=True)
        fun=ct.CDLL(str(lib)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(16700,16720)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
