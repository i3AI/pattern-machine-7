from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
L=8192;M=4096;N=L+8*M+4
def stream(rng,P,R):
    n=len(P);cdf=np.stack([P,R]).cumsum(3);a=rng.integers(2,size=N,dtype=np.int32)
    X=np.empty(N+1,np.int32);X[0]=rng.integers(n)
    for t,u in enumerate(rng.random(N)):X[t+1]=cdf[int(L+2*M<=t<L+5*M),X[t],a[t]].searchsorted(u)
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
    flip=rng.permutation(n)<n//2;R=P.copy();R[flip]=P[flip,::-1];assert np.allclose(P.mean(1),R.mean(1))
    a,X,o=stream(rng,P,R);Y=rng.random((n,32));real=P@np.linalg.matrix_power(P.mean(1),3)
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
    data=[];running=np.zeros((n,2,n));history=np.zeros(256)
    def count(l,t):
        return np.stack([A[l:t][a[l:t]==act].T@A[l+1:t+1][a[l:t]==act] for act in range(2)],1)
    def make(C,l,ref=None):
        b=filt(C,l,2*M)
        if ref is None:
            B=norm(C);op=np.concatenate([B,B@np.linalg.matrix_power(B.mean(1),3)],1).reshape(n,-1)
            V=(b[:M,None,:]@op[o[l:l+M]]).reshape(M,4,n)
            S=lib['countcenters'](V[:,:2],V[:,2:]);H=S.reshape(8,-1)
            ref=(C,op@H.T,(H*H).sum(1),S)
        return ref,encode(ref,l,b)
    for i in range(8):
        t=L+i*M;l=t-M;I=np.arange(t,t+M-4);J=np.arange(M-4)
        recent=count(l,t);running+=recent
        if not i:running+=count(0,l)
        C=np.ascontiguousarray(np.maximum(running,0)+1/n)
        D=np.ascontiguousarray(np.maximum(recent,0)+1/n)
        if not i:
            init,z=make(C,l);archive=receiver(z[:M],l);bank=archive.copy()
        else:_,z=make(C,l,init)
        _,basez=make(init[0],l,init);_,rz=make(D,l,init);_,newz=make(D,l)
        rows=dict(cumulative=(z,bank),recent=(rz,receiver(rz[:M],l)),answers=(basez,receiver(basez[:M],l)),rebuild=(newz,receiver(newz[:M],l)),archive=(basez,archive))
        pred={};code={}
        for k,(seq,H0) in rows.items():
            code[k]=seq[M:-4]
            pred[k]=norm(np.maximum(H0,0)+1/n).reshape(2,8,2,n)[:,code[k]]
        def evidence(v):return np.log(np.take_along_axis(v[0,J,a[I]],o[I+1],axis=1).sum(1))
        trail=np.r_[history,evidence(pred['archive'])-evidence(pred['recent'])]
        sums=np.r_[0,np.cumsum(trail)]
        use=sums[J+256]-sums[J]>=0;history=trail[-256:]
        pred['recall']=np.where(use[None,:,None,None],pred['archive'],pred['recent'])
        code['recall']=np.where(use,code['archive'],code['recent'])
        phys=R if 2<=i<5 else P
        targets=[phys[X[I]]@Y,(phys@np.linalg.matrix_power(phys.mean(1),3))[X[I]]@Y]
        models={}
        for k,Q in pred.items():
            m=dict(code=int(code[k][0]),probs=Q[:,0,a[t]],values=[])
            for f,h in enumerate([1,4]):
                v=Q[f]@Y;actual=targets[f]
                p=Q[f,J,a[I]];loss=(p*p).sum(1)+1-2*p[J,X[I+h]]
                gap=actual.max(1)-actual[J[:,None],v.argmax(1),np.arange(32)]
                m['values'].append(v[0,:,0])
                for name,arr in [('loss',loss),('regret',gap)]:
                    m[name+str(h)]=arr.mean();m['early'+name+str(h)]=arr[:1024].mean()
            models[k]=m
        data.append(dict(models=models,archive=use.mean(),early=use[:1024].mean(),obs=o[t],state=X[t],action=a[t],actual=[X[t+1],X[t+4]],true=[v[0,:,0] for v in targets]))
        bank+=receiver(z[M:],t)
    def val(i,k,v='regret1'):return data[i]['models'][k][v]
    adapt=[val(4,'recent')+.005<=val(4,'cumulative')]+[val(4,'recent',v)<=val(4,k,v)+.005 for k in ['rebuild','answers'] for v in ['loss1','regret1']]
    recall=[val(5,'recall','earlyregret1')+.005<=val(5,'recent','earlyregret1'),val(4,'recall')<=val(4,'recent')+.005,val(2,'recall','earlyregret1')<=val(2,'recent','earlyregret1')+.005]
    return dict(blocks=data,goal=Y[:,0],adapt=all(adapt),recall=all(recall),checks=adapt+recall)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        so=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here.parent/'265/filter.cpp'),'-o',str(so)],check=True)
        fun=ct.CDLL(str(so)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(17000,17020)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
