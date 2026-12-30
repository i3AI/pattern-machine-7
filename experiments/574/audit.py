from run import *
from itertools import combinations,product
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-7)
def ridge(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
for r in rows:
    n=r['n'];x,y,eps,q=setup(r['seed'],n,r['family'])
    pairs=list(combinations(range(n),2))+list(combinations(range(n,2*n),2))+list(product(range(n),range(n,2*n)))
    p=np.repeat(pairs,4,axis=0);s=np.tile(list(product([1,-1],repeat=2)),(len(pairs),1))
    M=np.zeros((len(p),2*n));M[np.arange(len(p))[:,None],p]=s/np.sqrt(2)
    Y=M@y;X=M@x;d=2*n*(n-1)
    assert np.allclose(np.linalg.norm(M,axis=1),1)
    for h,path in enumerate(r['paths']):
        ids=np.array(path['actions']);A=M[ids];T=len(ids)
        assert max(ids[:18*n])<2*d and min(ids[18*n:20*n])>=2*d
        truth=Y[ids].copy()
        for t in range(1,T):truth[t]+=.9*truth[t-1]
        levels=np.vstack([np.zeros((8,16)),truth])
        B=np.zeros_like(x);G=np.eye(2*n)*1.1;H=np.zeros_like(x)
        Z=np.zeros((T,32));checks=[];tab=np.zeros((len(p),16));count=np.full((len(p),2),1.1)
        target=Y[ids]+eps[:,32:]
        for t,g in enumerate(q):
            if h in (0,3) and t:
                G+=np.outer(A[t-1],A[t-1]);H+=np.outer(A[t-1],X[ids[t-1]]+eps[t-1,:32])
                B=np.linalg.solve(G,H)
                if t>=8:Z[t-8]=A[t-8]@B
            if h in (0,1,3) and t%8==0:
                active=np.arange(max(0,t-7));keep=active[ids[active]<d]
                z=A if h==1 else Z
                W=np.hstack([ridge(z[active],target[active,:8]),ridge(z[keep],target[keep,8:])])
                if t==18*n and h==0:
                    pred=M[2*d:]@ridge(A[keep],target[keep,8:])
                    eq(((pred-Y[2*d:,8:])**2).mean(),path['matched'])
            if h==2 and t>=8:
                a=ids[t-8];w=16 if a<d else 8
                for b,sig in [(a,1),(a^3,-1)]:
                    tab[b,:w]+=sig*target[t-8,:w];count[b,:w//8]+=1
            if h in (0,3):
                E=B@W
                if h==3:E[:,8:]=E[np.r_[1:n,0,n+1:2*n,n],8:]
            if h==1:E=W
            def pred(u):
                if h==4:return Y[u]
                if h==2:return (tab[u].reshape(-1,2,8)/count[u,:,None]).reshape(-1,16)
                return (E[p[u,0]]*s[u,:1]+E[p[u,1]]*s[u,1:])/np.sqrt(2)
            a=np.arange(d) if t<12*n or t>=20*n else np.arange(d,2*d) if t<18*n else np.arange(2*d,len(p))
            pl=pred(a)
            if t in (18*n,20*n):checks.extend(np.square(pl-Y[a]).reshape(-1,2,8).mean((0,2)))
            base=levels[t]
            for pulse in pred(ids[max(t-7,0):t]):base=.9*base+pulse
            base=.9*base
            pick=np.linalg.norm(pl+base-g,axis=1).argmin()
            b=ids[t];best=pick;pick=b-a[0];eq(np.linalg.norm(pl[pick]+base-g),np.linalg.norm(pl[best]+base-g));assert a[pick]==b
            for e in path['samples']:
                if e['t']==t:
                    for key,val in dict(pending=ids[max(t-7,0):t],state=levels[t],action=(p[b]+1)*s[b],goal=g,early=A[t]@B if h in (0,3) else [],earlyTarget=X[b],pulse=pl[pick],actual=Y[b],out=base+pl[pick],truth=truth[t]).items():eq(e[key],val)
        loss=((truth-q)**2).reshape(T,2,8).mean(2)
        c=[*checks,*[loss[n*l:n*b].mean() for l,b in [(10,12),(12,18),(18,20),(20,22),(0,22)]],loss[18*n:20*n,1].mean()]
        eq(c,path['cost']);eq(c,np.array(r['cost'])[:,h])
    assert r['win']==[r['cost'][6][0]<r['cost'][6][l] for l in [1,2,3]]
draw=np.random.default_rng([574,2]).choice(12,(50000,12))
def summary(d):
    lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
    return np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1)
for i,o in enumerate(stats):
    g=rows[i*12:i*12+12];a=np.array([r['cost'] for r in g])
    eq(a.mean(0),o['cost'])
    for j in range(5):eq(summary(a-a[:,:,j,None]),o['effects'][j])
    eq(summary(np.array([r['paths'][0]['matched'] for r in g])-a[:,1,0]),o['matched'])
print('Dense refits, combination menus, masks, decisions, measurements and estimates verified')
