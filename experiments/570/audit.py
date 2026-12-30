from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
for r in rows:
    n,k,j=r['n'],r['seed'],r['family'];L=12*n;m=n//2
    x,y,actions,lag,q,noise,eps=setup(k,n,j)
    idx=abs(actions)-1;s=np.sign(actions)
    pulse=y[idx]*s[:,None]
    T=np.zeros((L+1,8))
    for t in range(lag,L+1):T[t]=.9*T[t-1]+pulse[t-lag]
    z=np.zeros((L,32));a=np.zeros_like(x);count=np.zeros((len(x),1))
    for b in range(n):
        ids=np.where(idx==b)[0]
        vals=x[b]+s[ids,None]*eps[ids]
        z[ids[1:]]=vals[:-1].cumsum(0)/(1.1+np.arange(1,12)[:,None])
        a[b]=vals.sum(0);count[b]=12
    z*=s[:,None]
    D=T[12:]-T[11:-1]*.9+noise[12:L+1]-.9*noise[11:L]
    G=np.tile(np.eye(32)/1.1,(12,1,1));W=np.zeros((12,32,8))
    total=np.zeros((n,12,8));num=np.full((n,12,1),1.1)
    loss=np.zeros((2,12));h=np.arange(12)
    for t,d in enumerate(D,12):
        u=t-h-1;b=idx[u];X=z[u]
        pred=np.einsum('jk,jkl->jl',X,W)
        direct=s[u,None]*total[b,h]/num[b,h]
        loss+=((np.stack([pred,direct])-d)**2).mean(-1)
        num[b,h]+=1;total[b,h]+=s[u,None]*d
        f=(G@X[:,:,None])[:,:,0];gain=f/(1+(f*X).sum(1,keepdims=True))
        W+=gain[:,:,None]*(d-pred)[:,None,:]
        G-=gain[:,:,None]*f[:,None,:]
    eq(loss,r['loss']);eq([pred,direct],r['last']['fore']);eq(d,r['last']['target']);eq(actions[u],r['last']['buttons'])
    lags=[*list(loss.argmin(1)+1),lag,8,0];eq(lags,r['lags'])
    for l,path in zip(lags,r['paths']):
        hist=np.r_[actions,path['actions']];ids=abs(hist)-1;sign=np.sign(hist)
        truth=sign[:,None]*y[ids]
        for t in range(1,len(hist)):truth[t]+=.9*truth[t-1]
        err=((truth[L:]-q)**2).mean(1);eq(err,path['loss'])
        A=a.copy();C=count.copy()
        B=W[l-1] if l else 0*W[0]
        mse=np.square(A[:n]/(C[:n]+1.1)@B-y[:n]).mean()
        for t,g in enumerate(q,L):
            b=ids[t];sg=sign[t]
            p=A/(C+1.1)@B;level=truth[t-lag]+noise[t]
            base=level
            for v in range(t-l+1,t):base=base*.9+sign[v]*p[ids[v]]
            if l:
                base=base*.9
                menu=np.arange(n,n+m) if t<L+3*m else np.arange(n)
                trial=np.r_[menu+1,-menu-1]
                vals=base+np.vstack([p[menu],-p[menu]])-g
                assert hist[t]==trial[np.linalg.norm(vals,axis=1).argmin()]
            else:assert sg==0
            for e in path['samples']:
                if e['h']==t-L:
                    for key,val in dict(history=hist[t-12:t],action=hist[t],goal=g,level=level,truth=truth[t],pulse=sg*p[b],actual=sg*y[b],early=sg*A[b]/(C[b]+1.1),out=base+sg*p[b]).items():eq(e[key],val)
            if sg:A[b]+=x[b]+sg*eps[t];C[b]+=1
        eq([mse,err[:3*m].mean(),err[3*m:].mean(),err[:m//2].mean()],path['cost'])
    eq(np.array([p['cost'] for p in r['paths']]).T,r['cost'])
    assert r['win']==[r['cost'][1][h]<r['cost'][1][3] for h in (0,1,2)]
draw=np.random.default_rng([570,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,3]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Independent recursive inverses, timing, forecasts, actions and scores verified')
