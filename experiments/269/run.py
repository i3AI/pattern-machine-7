from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
L=8192;M=4096;N=L+6*M+4
def stream(rng,P):
    n=len(P);cdf=P.cumsum(2);a=rng.integers(2,size=N,dtype=np.int32)
    X=np.empty(N+1,np.int32);X[0]=rng.integers(n)
    for t,u in enumerate(rng.random(N)):X[t+1]=cdf[X[t],a[t]].searchsorted(u)
    values=rng.random((N+1,n));values[np.arange(N+1),X]=-1
    obs=rng.permuted(values.argsort(1)[:,:4],axis=1).astype(np.int32)
    return a,X,np.ascontiguousarray(obs)
from functools import lru_cache
lib=runpy.run_path(str(here.parent/'257/run.py'))
def align(z,targets):
    mat=np.bincount(8*z+targets,minlength=64).reshape(8,8)
    @lru_cache(None)
    def best(mask):
        if mask==255:return 0,()
        i=mask.bit_count();opts=[]
        for j in range(8):
            if not mask&(1<<j):
                val,perm=best(mask|(1<<j));opts.append((val+mat[i,j],(j,)+perm))
        return max(opts)
    score,p=best(0);assert score>=np.trace(mat)
    return np.array(p)
def run(seed,j,T,fun):
    rng=np.random.default_rng([seed,j]);n=len(T);s=rng.permutation(n);P=T[s][:,:,s]
    a,X,o=stream(rng,P);Y=rng.random((n,32));real=P@np.linalg.matrix_power(P.mean(1),3)
    d=3/(n-1);A=(np.eye(n)[o].sum(1)-d)/(1-d)
    def norm(x):return x/x.sum(-1,keepdims=True)
    def filt(C,t,size):
        b=np.zeros((size+1,4));l=np.zeros(1)
        assert fun(n,0,size,3,*[x.ctypes.data for x in (o[t:],a[t:],X[t:],C,b,l)])==0
        return b[:size]
    def encode(sender,t,b):
        C,W,bias,S=sender
        return (bias-2*(b[:,None,:]@W[o[t:t+len(b)]])[:,0]).argmin(1)
    def receiver(z,t):
        ids=2*z[:-4]+a[t:t+M-4];U=np.eye(16)[ids].T
        return np.stack([U@A[t+h:t+M-4+h] for h in (1,4)])
    data=[];counts=np.zeros((n,2,n));prev=None
    for block in range(6):
        t=L+block*M;l=t-M;start=l if block else 0
        for act in range(2):
            sel=a[start:t]==act
            counts[:,act]+=A[start:t][sel].T@A[start+1:t+1][sel]
        C=np.ascontiguousarray(np.maximum(counts,0)+1/n);B=norm(C)
        b=filt(C,l,2*M)
        op=np.concatenate([B,B@np.linalg.matrix_power(B.mean(1),3)],axis=1).reshape(n,-1)
        V=(b[:M,None,:]@op[o[l:t]]).reshape(M,4,n)
        S=lib['countcenters'](V[:,:2],V[:,2:]);H=S.reshape(8,-1)
        sender=C,op@H.T,(H*H).sum(1),S
        zs=encode(sender,l,b);train=zs[:M];z=zs[M:]
        replay=receiver(train,l)
        if prev is None:
            initial=sender;oldop=op;fixed=sender;anchors=sender
            remap=np.arange(8);pz=train
            frozen=encode(sender,l,filt(C,l,7*M))[M:]
            bank={k:replay.copy() for k in ['frozen','naive','align','weights','centers','reset']}
        else:
            pz=encode(prev,l,filt(prev[0],l,M));remap=align(train,remap[pz])
        raw=(pz==train).mean()
        if block==0:oldAligned=train
        else:oldAligned=lastmap[pz]
        agree=(oldAligned==remap[train]).mean()
        assert agree+1e-10>=raw
        oldb=filt(fixed[0],l,M)
        priorW=encode(fixed,l,oldb)
        priorA=encode(anchors,l,oldb)
        prev=sender;lastmap=remap
        fixed=(C,*initial[1:])
        anchors=(C,op@initial[3].reshape(8,-1).T,initial[2],initial[3])
        fw=encode(fixed,l,b);fa=encode(anchors,l,b)
        original=encode(initial,l,filt(initial[0],l,2*M))[M:]
        for matrix,code in [(oldop,fw[M]),(op,fa[M])]:
            vec=b[M]@matrix[o[t]]
            dist=((initial[3].reshape(8,-1)-vec)**2).sum(1)
            assert dist[code]-dist.min()<1e-10
        codes=dict(frozen=frozen[block*M:(block+1)*M],naive=z,align=remap[z],replay=z,teacher=z,weights=fw[M:],centers=fa[M:],reset=original)
        I=np.arange(t,t+M-4);J=np.arange(M-4);truth=real[X[I]]@Y;best=truth.max(1);models={}
        for k,q in codes.items():
            Z=q[:-4]
            if k=='teacher':short=S[Z,:2];long=S[Z,2:]
            else:
                H0=replay if k=='replay' else bank[k]
                short,long=norm(np.maximum(H0,0)+1/n).reshape(2,8,2,n)[:,Z]
            def loss(v,h):
                f=v[J,a[I]];return ((f*f).sum(1)+1-2*f[J,X[I+h]]).mean()
            val=long@Y;act=val.argmax(1)
            models[k]=dict(early=loss(short,1),loss=loss(long,4),error1=((short-P[X[I]])**2).sum(2).mean(),error4=((long-real[X[I]])**2).sum(2).mean(),regret=(best-truth[J[:,None],act,np.arange(32)]).mean(),code=q[0],one=short[0],four=long[0],values=val[0,:,0])
            if k in bank:bank[k]+=receiver(q,t)
        data.append(dict(models=models,stableW=(fw[:M]==priorW).mean(),stableA=(fa[:M]==priorA).mean(),raw=raw,agree=agree,obs=o[t],state=X[t],action=a[t],one=X[t+1],four=X[t+4],truth=truth[0,:,0]))
    def late(k):return np.mean([[x['models'][k][v] for v in ['early','loss','regret']] for x in data[-3:]],0)
    e=late('align');delta=e-late('replay')
    checks=[e[1]+.005<=late('naive')[1],delta[0]<=.01,delta[1]<=.005,delta[2]<=.002]
    extra={}
    for k in ['weights','centers','reset']:
        df=late(k)-late('frozen');dr=late(k)-late('replay')
        test=[min(df[:2])<=-.005,df[0]<=.005,df[1]<=.005,df[2]<=.002,dr[0]<=.01,dr[1]<=.005,dr[2]<=.002]
        extra[k]=dict(ok=all(test),parts=test)
    return dict(extra=extra,blocks=data,goal=Y[:,0],checks=checks,passed=all(checks),refresh=bool(e[1]+.005<=late('frozen')[1] and e[2]<=late('frozen')[2]+.002))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        so=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here.parent/'265/filter.cpp'),'-o',str(so)],check=True)
        fun=ct.CDLL(str(so)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(16900,16920)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
