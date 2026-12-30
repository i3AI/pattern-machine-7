from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(16,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
for r in rows:
    n=r['n'];z,W,fixed,old,menus,g,noise,eps=world(r['seed'],n,r['c'])
    assert len(set(map(tuple,old)))==8*n and not set(map(tuple,old)).intersection(map(tuple,menus[n:2*n].reshape(-1,2)))
    eq(menus[:n],menus[2*n:]);eq(g[:n],g[2*n:])
    eq(np.bincount(old.ravel()),np.full(n*2,8))
    T=8*n;Y=lift(z[menus])@W;truth=Y[n:2*n].reshape(-1,4)
    dist=np.mean((Y-g[:,None])**2,2)
    for a in [0,2]:
        sl=slice(a*n,(a+1)*n)
        dist[sl]=np.mean((Y[sl,:,:2]-g[sl,None,:2])**2,2)
    actions=np.array(r['actions']);loss=[]
    for j in range(6):
        chosen=np.all(menus==actions[:,j,None],axis=2)
        assert np.all(chosen.sum(1)==1)
        loss.append(dist[chosen]-dist.min(1))
        if j==5:
            eq(loss[-1],np.zeros(3*n));continue
        pairs=np.vstack([old,actions[:,j]])
        teach=lift(z[pairs])@W+eps
        observed=z[pairs]+noise
        def encode(p,local):
            if j==4:
                u=np.zeros((len(p),n*2));np.put_along_axis(u,p,1,axis=1);return u
            return lift(local[p])[:,:8 if j==1 else 24]
        local=fixed.copy() if j==2 else np.zeros_like(z)
        s=np.zeros_like(z);cnt=np.zeros(n*2)
        train=np.zeros((11*n,[24,8,24,24,2*n][j]))
        for t,ij in enumerate(pairs):
            a=t-T
            if a>=0:
                b=t-5
                if j!=4 or a%32==0:
                    x=train[:b];w=solve(x,teach[:b])
                    if j==4:P=np.linalg.inv(x.T@x+1.1*np.eye(2*n))
                else:
                    v=train[b-1];u=P@v;P-=np.outer(u,u)/(1+v@u)
                    w+=np.outer(P@v,teach[b-1]-v@w)
                if not a:
                    test=encode(menus[n:2*n].reshape(-1,2),local)
                    eq(np.mean((test@w-truth)**2),r['cost'][3][j])
                y=encode(menus[a],local)@w;d=4 if n<=a<2*n else 2
                score=((y[:,:d]-g[a,:d])**2).mean(1)
                eq(score[chosen[a]][0],score.min())
                for e in r['samples']:
                    if t==e['t']:
                        eq(y,e['preds'][j]);eq(e['menu'],menus[a]);eq(e['actual'],Y[a]);eq(e['preds'][5],Y[a]);eq(e['goal'],g[a]);eq(e['codes'][j],local[menus[a]])
                        eq(menus[a,e['choices']],actions[a])
            train[t]=encode(ij[None],local)[0]
            if j<2:
                s[ij]+=observed[t];cnt[ij]+=1;local[ij]=s[ij]/(1.1+cnt[ij,None])
            if j==3:local[ij]=observed[t]
    eq(np.array(loss).T,r['reg']);eq(np.array(loss).T.reshape(3,n,6).mean(1),r['cost'][:3])
    for e in r['samples']:eq(e['regret'],np.array(loss)[:,e['t']-T])
draws=np.random.default_rng([586,2]).integers(0,12,(50000,12))
for i in range(4):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5]):
        diff=a-a[:,:,[ref]]
        for m in range(4):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
