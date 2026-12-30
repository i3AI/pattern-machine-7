from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
src=runpy.run_path(str(here.parent/'233/run.py'))
L=4096
def d2(x,c):return (x*x).sum(1)[:,None]+(c*c).sum(1)-2*(x@c.T)
def fit(V,k,w=None):
    x=V.reshape(len(V),-1)
    if w is None:w=np.ones(len(x))
    c=[x[w.argmax()]];d=np.full(len(x),np.inf)
    for i in range(k-1):
        d=np.minimum(d,((x-c[-1])**2).sum(1));c.append(x[d.argmax()])
    c=np.array(c)
    for _ in range(12):
        z=d2(x,c).argmin(1)
        for i in range(k):
            mask=z==i
            if w[mask].sum():c[i]=w[mask]@x[mask]/w[mask].sum()
    return c.reshape((k,)+V.shape[1:]),d2(x,c).argmin(1)
def assign(V,C):return d2(V.reshape(len(V),-1),C.reshape(len(C),-1)).argmin(1)
def countcenters(A,F):
    both=np.concatenate([A,F],axis=1)
    parents,u=fit(F[:L],4)
    children=[]
    for j0 in range(4):
        sub=A[:L][u==j0]
        if len(sub)<2:children.extend([sub[0] if len(sub) else A[:L].mean(0)]*2)
        else:children.extend(fit(sub,2)[0])
    children=np.array(children)
    def combined():return np.concatenate([children,np.repeat(parents,2,axis=0)],axis=1)
    free=combined()
    for _ in range(12):
        fi=assign(both[:L],free)
        for v in range(8):
            if np.any(fi==v):free[v]=both[:L][fi==v].mean(0)
    return free
def collect(P,rng):
    n=len(P);cdf=P.cumsum(2);i=rng.integers(n);C=np.zeros_like(P);H=C.copy();q=[]
    for a,u in zip((rng.random(32768)<.5).astype(int),rng.random(32768)):
        j=cdf[i,a].searchsorted(u);C[i,a,j]+=1;q.append((i,a))
        if len(q)==4:
            x,v=q.pop(0);H[x,v,j]+=1
        i=j
    assert H.sum()==32765
    cnt=H.sum(2,keepdims=True)
    return C,np.where(cnt>0,H/np.maximum(cnt,1),H.sum((0,1))/H.sum())
def run(seed,j,P):
    rng=np.random.default_rng([seed,j]);n=len(P);s=rng.permutation(n);P=P[s][:,:,s]
    C,H=collect(P,rng);B=src['estimate'](C)[0];prior=C.sum((1,2))/C.sum()
    N=2*L+4;X=np.empty(N+1,int);X[0]=rng.integers(n);a=rng.integers(2,size=N)
    b=np.empty((N,8),int);post=np.zeros((N,n));p=prior
    for i in range(N):
        x=X[i];t=rng.choice(n-1,7,replace=False);t+=t>=x;b[i]=rng.permutation(np.r_[t,x])
        v=p[b[i]]
        if not v.sum():v=prior[b[i]]
        post[i,b[i]]=v/v.sum()
        p=post[i,b[i]]@B[b[i],a[i]]
        X[i+1]=rng.choice(n,p=P[x,a[i]])
    def predict(x):return (x@B.reshape(n,-1)).reshape(-1,2,n)
    Z=post[:2*L];A=predict(Z);D=np.linalg.matrix_power(B.mean(1),3)
    F=A@D;U=B[Z.argmax(1)]@D;S,h=fit(A[:L],8);short=assign(A[L:],S)
    R,lookup=fit(S@D,4,np.bincount(h,minlength=8))
    Q={'full':(F[L:],None),'first':((S@D)[short],short),'repeat':(R[lookup[short]],lookup[short])}
    for name,V in [('direct',F),('mode',U),('belief',Z)]:
        centers,_=fit(V[:L],4);z=assign(V[L:],centers)
        if name=='belief':centers=predict(centers)@D
        Q[name]=(centers[z],z)
    Q['mean']=(np.broadcast_to(F[:L].mean(0),F[L:].shape),np.zeros(L,int))
    both=np.concatenate([A,F],axis=1)
    c,train=fit(both[:L],8)
    z=assign(both[L:],c)
    D4,upper=fit(c[:,2:],4,np.bincount(train,minlength=8))
    Q['flexible']=(c[z,2:],z)
    Q['nested']=(D4[upper[z]],upper[z])
    shortM=dict(first=S[short],full=A[L:],nested=c[z,:2],flexible=c[z,:2])
    low=dict(nested=z,flexible=z,first=short)
    parents,u=fit(F[:L],4)
    children=[]
    for j0 in range(4):
        sub=A[:L][u==j0]
        if len(sub)<2:children.extend([sub[0] if len(sub) else A[:L].mean(0)]*2)
        else:children.extend(fit(sub,2)[0])
    children=np.array(children)
    def combined():return np.concatenate([children,np.repeat(parents,2,axis=0)],axis=1)
    lon=assign(F[L:],parents)
    lonS=np.array([A[:L][u==v].mean(0) if np.any(u==v) else A[:L].mean(0) for v in range(4)])
    low['longonly']=lon;shortM['longonly']=lonS[lon];Q['longonly']=(parents[lon],lon)
    init=combined()
    ii=assign(both[L:],init)
    low['initial']=ii;shortM['initial']=children[ii];Q['initial']=(parents[ii//2],ii//2)
    free=init.copy()
    for _ in range(12):
        fi=assign(both[:L],free)
        for v in range(8):
            if np.any(fi==v):free[v]=both[:L][fi==v].mean(0)
    ff=assign(both[L:],free)
    low['free']=ff;shortM['free']=free[ff,:2];Q['free']=(free[ff,2:],ff)
    for _ in range(12):
        ix=assign(both[:L],combined())
        for j0 in range(8):
            mask=ix==j0
            if mask.any():children[j0]=A[:L][mask].mean(0)
        for j0 in range(4):
            mask=ix//2==j0
            if mask.any():parents[j0]=F[:L][mask].mean(0)
    low['top']=t=assign(both[L:],combined())
    shortM['top']=children[t];Q['top']=(parents[t//2],t//2)
    tr=assign(both[:L],combined())
    dec=np.array([F[:L][tr==v].mean(0) if np.any(tr==v) else parents[v//2] for v in range(8)])
    low['split']=t;shortM['split']=children[t];Q['split']=(dec[t],t)
    fc=(Z@H.reshape(n,-1)).reshape(-1,2,n)
    cc=countcenters(A,fc)
    checks={};exact=P@np.linalg.matrix_power(P.mean(1),3)
    for label,K,centers,V in [('compiled',B@D,free,F),('count',H,cc,fc)]:
        matrix=np.concatenate([B,K],axis=1).reshape(n,-1)
        centers2=centers.reshape(8,-1)
        W=matrix@centers2.T;bias=(centers2**2).sum(1)
        ids=b[L:2*L];weights=np.take_along_axis(Z[L:],ids,axis=1)
        score=bias-2*(weights[:,None,:]@W[ids])[:,0]
        code=score.argmin(1)
        dist=d2(np.concatenate([A[L:],V[L:]],axis=1).reshape(L,-1),centers2)
        orig=dist.argmin(1)
        assert np.max(dist[np.arange(L),code]-dist.min(1))<=1e-10
        checks[label]=dict(ties=int((orig!=code).sum()),error=((K-exact)**2).sum(-1).mean(),maxgap=(dist[np.arange(L),code]-dist.min(1)).max())
        for tag,idx in [(label,code),(label+'explicit',orig)]:
            if tag=='compiledexplicit':
                assert np.array_equal(orig,ff)
                continue
            low[tag]=idx;shortM[tag]=centers[idx,:2];Q[tag]=(centers[idx,2:],idx)
    pairs=len(np.unique(4*short+Q['direct'][1]))
    y=rng.random((n,32));true=P@np.linalg.matrix_power(P.mean(1),3)@y
    I=np.arange(L,2*L);J=np.arange(L);best=true[X[I]].max(1)
    def loss(v,h):
        q=v[J,a[I]];return ((q*q).sum(1)+1-2*q[J,X[I+h]]).mean()
    M={};examples=[0,1,2,3]
    for k,(q,z) in Q.items():
        assert np.allclose(q.sum(2),1)
        values=q@y;act=values.argmax(1);chosen=true[X[I,None],act,np.arange(32)]
        gap=best-chosen;assert gap.min()>-1e-10
        m=dict(loss=loss(q,4),regret=gap.mean(),dist=((q-F[L:])**2).sum(2).mean(),used=len(np.unique(z)) if z is not None else None,values=values[examples,:,0],codes=z[examples] if z is not None else None,prob=q[examples,a[I[examples]]])
        if k in shortM:
            v=shortM[k]
            if k in low:m.update(low=low[k][examples],shortUsed=len(np.unique(low[k])))
            m.update(early=loss(v,1),earlyProb=v[examples,a[I[examples]]])
        M[k]=m
    def better(k,l,b,r):return M[k]['loss']+b<=M[l]['loss'] and M[k]['regret']+r<=M[l]['regret']
    T=I[examples]
    for k in ['flexible','nested','top','free','initial','longonly','split','compiled','count','countexplicit']:
        m=M[k];m['checks']=[bool(m['early']<=M['first']['early']+.01),bool(m['loss']<=M['direct']['loss']+.005),bool(m['regret']<=M['direct']['regret']+.002),bool(j!=2 or m['regret']+.005<=M['repeat']['regret'])]
        m['pass']=all(m['checks'])
        m['near']=[bool(m[key]<=M['top'][key]+eps) for key,eps in [('early',.01),('loss',.005),('regret',.002)]]
        m['sub']=m['pass'] and all(m['near'])
    matched=all(M['count'][key]<=M['free'][key]+tol for key,tol in [('early',.01),('loss',.005),('regret',.002)])
    return dict(checks=checks,matched=bool(matched),pairs=pairs,models=M,useful=bool(better('direct','mode',.005,.002)),reuse=bool(better('repeat','direct',-.005,-.002) and better('repeat','mean',.005,.002)),cases=dict(candidates=b[T],posterior=post[T[:,None],b[T]],action=a[T],state=X[T],one=X[T+1],four=X[T+4],truth=true[X[T],:,0],goal=y[:,0]),lookup=lookup)
if __name__=='__main__':
    worlds=list(src['base']['worlds']())
    rows=[dict(seed=i,**{name:run(i,j,P) for j,(name,P,g) in enumerate(worlds)}) for i in range(15700,15720)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
