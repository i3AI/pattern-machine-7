from pathlib import Path
import ctypes as ct,tempfile,subprocess,runpy,json,numpy as np,itertools
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'228/run.py'))
msg=runpy.run_path(str(here.parent/'257/run.py'))
L=8192;M=4096;N=L+21*M
def run(seed,j,T,fun):
    rng=np.random.default_rng([seed,j]);evict=np.random.default_rng([seed,j,1234])
    n=len(T);s=rng.permutation(n);P=np.repeat(T[s][:,:,s][None],4,axis=0)
    for k in range(1,4):
        f=rng.permutation(n)<n//2;P[k,f]=P[k,f][:,::-1]
    bounds=L+np.r_[0,np.cumsum(rng.permutation([2,2,2,3,4,4,4]))]*M;bounds[1:-1]+=rng.integers(-768,769,size=6)
    ctx=np.r_[np.zeros(L,int),np.repeat([0,1,2,1,3,2,0],np.diff(bounds))]
    a=rng.integers(2,size=N,dtype=np.int32);cdf=P.cumsum(3)
    X=np.empty(N+1,np.int32);X[0]=rng.integers(n)
    for t,u in enumerate(rng.random(N)):X[t+1]=cdf[ctx[t],X[t],a[t]].searchsorted(u)
    values=rng.random((N+1,n));values[np.arange(N+1),X]=-1
    o=np.ascontiguousarray(rng.permuted(values.argsort(1)[:,:4],axis=1),dtype=np.int32)
    Y=rng.random((n,32));true=P@Y;d=3/(n-1);A=(np.eye(n)[o].sum(1)-d)/(1-d)
    def norm(x):return x/x.sum(-1,keepdims=True)
    def filt(C,l):
        b=np.zeros((2*M+1,4));loss=np.zeros(1)
        assert fun(n,0,2*M,3,*[x.ctypes.data for x in (o[l:],a[l:],X[l:],C,b,loss)])==0
        return b[:-1]
    refs={};banks={k:[] for k in ['distinct','fifo','time','table','recent']}
    out={k:dict(trace=[],scores=[]) for k in banks}
    origins=[];examples=[];reward=(Y[:,0])
    for i in range(21):
        t=L+i*M;l=t-M;start=l if i else 0
        C=np.empty((n,2,n))
        for act in range(2):
            sel=a[start:t]==act
            C[:,act]=np.maximum(A[start:t][sel].T@A[start+1:t+1][sel],0)+1/n
        refs[i]=[C,None];origins.append(int(np.bincount(ctx[l:t]).argmax()))
        pred={};evidence={};zs={};J=np.arange(M);I=t+J
        for id0,(table,decoder) in refs.items():
            b=filt(table,l)
            if i==0:
                B=norm(C);op=np.concatenate([B,B@np.linalg.matrix_power(B.mean(1),3)],axis=1).reshape(n,-1)
                V=(b[:M,None,:]@op[o[l:t]]).reshape(M,4,n)
                H=msg['countcenters'](V[:,:2],V[:,2:]).reshape(8,-1);W=op@H.T;bias=(H*H).sum(1)
            z=(bias-2*(b[:,None,:]@W[o[l:t+M]])[:,0]).argmin(1)
            if decoder is None:
                ids=2*z[:3840]+a[l:l+3840]
                decoder=norm(np.maximum(np.eye(16)[ids].T@A[l+1:l+3841],0)+1/n).reshape(8,2,n)
                refs[id0][1]=decoder
            zs[id0]=z[M:];pred[id0]=decoder[z[M-512:]]
            # Index one recorded action per start.
            probs=pred[id0][np.arange(256,M+512),a[t-256:t+M]]
            log=np.log(np.take_along_axis(probs,o[t-255:t+M+1],axis=1).sum(1))
            cum=np.r_[0,np.cumsum(log)]
            evidence[id0]=cum[256:256+M]-cum[:M]
        for k,bank in banks.items():
            bank.append(i)
            if k=='recent':bank[:]=[i]
            elif len(bank)>3:
                if k=='distinct':
                    _,old,_=min((np.mean((pred[x][:512]-pred[y][:512])**2),x,y) for x,y in itertools.combinations(bank,2))
                    bank.remove(old)
                elif k=='time':
                    _,old,_=min((y-x,x,y) for x,y in itertools.combinations(bank,2))
                    bank.remove(old)
                elif k=='table':
                    D={r:norm(refs[r][0]) for r in bank}
                    _,old,_=min((np.mean((D[x]-D[y])**2),x,y) for x,y in itertools.combinations(bank,2))
                    bank.remove(old)
                else:bank.pop(0)
            ids=np.array(bank[::-1]);ix=np.stack([evidence[x] for x in ids]).argmax(0)
            chosen=ids[ix];q=np.stack([pred[x][512:] for x in ids])[ix,J]
            allval=np.stack([refs[x][1]@Y for x in ids])
            v=allval[ix,np.stack([zs[x] for x in ids])[ix,J]]
            actual=true[ctx[I],X[I]];act=v.argmax(1)
            assert np.allclose(v[:5],q[:5]@Y)
            regret=(actual.max(1)-actual[J[:,None],act,np.arange(32)]).mean(1)
            p=q[J,a[I]];loss=(p*p).sum(1)+1-2*p[J,X[I+1]]
            avail=np.isin(ctx[I],np.array(origins)[ids]);hit=np.array(origins)[chosen]==ctx[I]
            out[k]['scores'].append(np.column_stack([regret,loss,avail,hit]))
            out[k]['trace'].append(dict(bank=bank.copy(),selected=int(chosen[0]),code=int(zs[chosen[0]][0]),q=q[0],values=v[0,:,0]))
        refs={k:v for k,v in refs.items() if any(k in h for h in banks.values())}
        examples.append(dict(obs=o[t],state=X[t],action=a[t],next=X[t+1],true=actual[0,:,0],ctx=int(ctx[t])))
    for k,m in out.items():
        scores=np.vstack(m.pop('scores'));e=bounds-L
        m['early']=np.array([scores[t:t+1024].mean(0) for t in e[:-1]])
        m['late']=np.array([scores[t-1024:t].mean(0) for t in e[1:]])
        m['returns']=m['early'][[3,5]].mean(0);m['new']=m['early'][[1,2,4]].mean(0)
    def metrics(k):
        m=out[k]
        return np.array([m['early'][[3,5,6],0].mean(),m['new'][0],m['late'][:,0].mean()])
    diffs={k:metrics(k)-metrics('distinct') for k in ['time','table']}
    checks=[bool(v[0]>=.005 and min(v[1:])>=-.005) for v in diffs.values()]
    return dict(models=out,checks=checks,passed=all(checks),near={k:bool(v.max()<=.005) for k,v in diffs.items()},examples=examples,goal=reward,origins=origins,bounds=bounds-L)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        so=Path(path)/'track.so'
        subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here.parent/'265/filter.cpp'),'-o',str(so)],check=True)
        fun=ct.CDLL(str(so)).track;fun.argtypes=[ct.c_int]*4+[ct.c_void_p]*6;fun.restype=ct.c_int
        worlds=list(base['worlds']())
        rows=[dict(seed=i,**{name:run(i,j,P,fun) for j,(name,P,g) in enumerate(worlds)}) for i in range(17200,17220)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
