from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
src=runpy.run_path(str(here.parent/'257/run.py'));base=src['src'];L=4096
def future(P,r):return np.linalg.matrix_power((1-r)*P[:,0]+r*P[:,1],3)
def tab(key,out,m,n,fallback):
    H=np.bincount(key*n+out,minlength=m*n).reshape(m,n)
    cnt=H.sum(1,keepdims=True)
    return np.where(cnt>0,H/np.maximum(cnt,1),fallback),cnt
def simulated(rng,p,W,bias):
    n=p.shape[1];vectors=[]
    for u in range(0,len(p),128):
        f=p[u:u+128];m=len(f);r=np.arange(m)[:,None,None]
        b=np.empty((m,128,8),int)
        b[:,:,0]=(rng.random((m,128,1))>f.cumsum(1)[:,None,:]).sum(2)
        for j in range(1,8):
            x=rng.integers(n,size=(m,128))
            while True:
                bad=(b[:,:,:j]==x[:,:,None]).any(2)
                if not bad.any():break
                x[bad]=rng.integers(n,size=bad.sum())
            b[:,:,j]=x
        w=f[r,b];w/=w.sum(2,keepdims=True)
        code=(bias-2*(w[:,:,None,:]@W[b])[:,:,0]).argmin(2)
        vectors.append(np.eye(8)[code].reshape(m,2,64,8).mean(2))
    return np.concatenate(vectors)
def run(seed,j,P):
    rng=np.random.default_rng([seed,j]);n=len(P);s=rng.permutation(n);P=P[s][:,:,s]
    C,_=base['sample'](P,rng);B=base['estimate'](C)[0];prior=C.sum((1,2))/C.sum()
    rates=np.full(8192+4096+4096+4,.5);N=L+len(rates);X=np.empty(N+1,int);X[0]=rng.integers(n)
    a=(rng.random(N)<np.r_[np.full(L,.5),rates]).astype(int)
    b=np.empty((N,8),int);post=np.zeros((N,n));p=prior
    for i in range(N):
        x=X[i];t=rng.choice(n-1,7,replace=False);t+=t>=x;b[i]=rng.permutation(np.r_[t,x])
        v=p[b[i]]
        if not v.sum():v=prior[b[i]]
        post[i,b[i]]=v/v.sum()
        p=post[i,b[i]]@B[b[i],a[i]]
        X[i+1]=rng.choice(n,p=P[x,a[i]])
    A=(post@B.reshape(n,-1)).reshape(N,2,n)
    def fit(r):
        d=future(B,r);M=np.concatenate([B,B@d],1).reshape(n,-1)
        c=src['countcenters'](A[:L],A[:L]@d);v=c.reshape(8,-1)
        return c,M@v.T,(v*v).sum(1),d
    initial=fit(.5)
    c,W,bias,d=initial
    weights=np.take_along_axis(post,b,axis=1)
    z=(bias-2*(weights[:,None,:]@W[b])[:,0]).argmin(1)
    key=z*2+a;hist=np.roll(key,1)*16+key
    T=np.arange(L,L+8188);V=np.arange(L+8192,L+8192+4092);I=np.arange(L+12288,L+16384)
    target=np.eye(8)[z[I+1]];external=np.eye(n)[X[I+4]]
    def loss(q,t):return ((q-t)**2).sum(1).mean()
    M={}
    def add(k,q,t=target,**kwargs):
        assert np.allclose(q.sum(1),1)
        M[k]=dict(loss=loss(q,t),prob=q[:4],**kwargs)
    for label,U in [('small',T[:2048]),('',T)]:
        marginal=np.eye(8)[z[U+1]].mean(0)
        Q,_=tab(key[U],z[U+1],16,8,marginal)
        H,cnt=tab(hist[U],z[U+1],256,8,Q[np.arange(256)%16])
        val=np.eye(8)[z[V+1]];best=np.inf
        for alpha in (0,4,16,64,256,None):
            w=0 if alpha is None else cnt/np.maximum(1,cnt+alpha)
            S=w*H+(1-w)*Q[np.arange(256)%16]
            err=loss(S[hist[V]],val)
            if err<best:best=err;pred=S;chosen=alpha
        add(label+'markov',Q[key[I]]);add(label+'history',pred[hist[I]],alpha=chosen)
    add('constant',np.broadcast_to(marginal,target.shape))
    sims=simulated(rng,A[I,a[I]],W,bias)
    cross=((sims[:,0]-target)*(sims[:,1]-target)).sum(1).mean()
    add('detail',sims.mean(1),corrected=cross)
    m=np.eye(n)[X[T+4]].mean(0)
    F,_=tab(key[T],X[T+4],16,n,m)
    E,_=tab(key[T],X[T+1],16,n,np.eye(n)[X[T+1]].mean(0))
    Qbar=Q.reshape(8,2,8).mean(1);Ebar=E.reshape(8,2,n).mean(1)
    add('propagate',(Q@Qbar@Qbar@Ebar)[key[I]],external)
    add('direct',F[key[I]],external)
    add('full',A[I,a[I]]@d,external)
    add('marginal',np.broadcast_to(m,external.shape),external)
    v={k:q['loss'] for k,q in M.items()}
    checks=[v['markov']-v['history']<=.005,v['markov']-cross<=.005,v['constant']-v['markov']>=.01,v['propagate']-v['direct']<=.005,v['marginal']-v['propagate']>=.005]
    e=I[:4]
    return dict(models=M,checks=checks,passed=all(checks),private=bool(v['markov']-cross>=.01 and v['markov']-v['history']<.01),previous=z[e-1],prevAction=a[e-1],code=z[e],action=a[e],next=z[e+1],name=X[e+4],candidates=b[e],belief=weights[e])
if __name__=='__main__':
    worlds=list(base['base']['worlds']())
    rows=[dict(seed=i,**{name:run(i,j,P) for j,(name,P,g) in enumerate(worlds)}) for i in range(15900,15920)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
