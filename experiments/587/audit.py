from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def alternative(h,p,y,G):
    wide=solve(lift(h[p]),y);M=wide[24:].reshape(12,12,4)
    def directions(i,j):
        A=wide[12*j:12*j+12]
        if i==0:A=np.c_[A,np.moveaxis(M,j,0).reshape(12,-1)]
        if i==3:
            B=np.split(h,2)[j];A=(B-B.mean(0)).T
        if i==1:return np.eye(12)
        if i==4:return np.eye(12)[:,:4]
        if i==5:return G[j]
        return np.linalg.svd(A,full_matrices=False)[0][:,:4]
    def reduced(a,P):return np.stack([a[:,i]@P[i] for i in range(2)],1)
    models=[]
    for i in range(6):
        P=np.stack([directions(i,j) for j in range(2)])
        models.append((P,wide if i==1 else solve(lift(reduced(h[p],P)),y)))
    return models
for r in rows:
    k,n,c=r['seed'],r['n'],r['c'];T=n*8
    z,s,G,W,old,menus,g,noise,eps,intro=world(k,n,c)
    for j in range(2):eq(s[j*2*n:(j+1)*2*n]@G[j],z[j*2*n:(j+1)*2*n])
    assert np.all(old%n>=0) and np.all(old%(2*n)<n) and np.all(menus[n:2*n]%(2*n)>=n)
    eq(menus[:n],menus[2*n:]);eq(g[:n],g[2*n:])
    Y=lift(z[menus])@W;dist=np.mean((Y-g[:,None])**2,2)
    for b in [0,2]:
        sl=slice(b*n,(b+1)*n)
        dist[sl]=np.mean((Y[sl,:,:2]-g[sl,None,:2])**2,2)
    actions=np.array(r['actions']);loss=[];ids=np.r_[n:2*n,3*n:4*n]
    for j in range(7):
        chosen=np.all(menus==actions[:,j,None],axis=2)
        assert np.all(chosen.sum(1)==1)
        loss.append(dist[chosen]-dist.min(1))
        if j==6:
            eq(loss[-1],np.zeros(3*n));continue
        pairs=np.vstack([old,actions[:,j]])
        teach=lift(z[pairs])@W+eps;obs=s[pairs]+noise
        total=np.zeros_like(s);count=np.zeros(len(s))
        np.add.at(total,pairs[:T],obs[:T]);np.add.at(count,pairs[:T],1)
        for a,v in enumerate(menus):
            if a==n:
                total[ids]+=s[ids]+intro;count[ids]+=1
            t=T+a;h=total/(1.1+count[:,None])
            if a%32==0:
                fits=alternative(h,pairs[:t-5],teach[:t-5],G)
                P,U=fits[j]
                if j==0 and a==n:
                    for b,(B,M) in enumerate(fits):
                        z2=np.einsum('...ij,ijk->...ik',h[menus[n:2*n]],B)
                        eq(np.mean((lift(z2)@M-Y[n:2*n])**2),r['cost'][3][b])
                        eq(np.sum((B.transpose(0,2,1)@G)**2,(1,2))/4,r['angles'][b])
            code=np.einsum('bij,ijk->bik',h[v],P)
            pred=lift(code)@U;d=4 if n<=a<2*n else 2
            score=np.mean((pred[:,:d]-g[a,:d])**2,1)
            eq(score[chosen[a]][0],score.min())
            for e in r['samples']:
                if e['t']==t:
                    eq(e['preds'][j],pred);eq(e['menu'],v);eq(e['actual'],Y[a]);eq(e['preds'][6],Y[a]);eq(e['goal'],g[a]);eq(v[e['choices']],actions[a])
                    if not j:eq(e['inputs'],h[v])
                    eq(np.linalg.norm(e['codes'][j],axis=2),np.linalg.norm(code,axis=2))
            total[pairs[t]]+=obs[t];count[pairs[t]]+=1
    eq(np.array(loss).T,r['reg']);eq(np.array(loss).T.reshape(3,n,7).mean(1),r['cost'][:3])
    for e in r['samples']:eq(e['regret'],np.array(loss)[:,e['t']-T])
draws=np.random.default_rng([587,2]).integers(0,12,(50000,12))
for i in range(4):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,1]):
        diff=a-a[:,:,[ref]]
        for m in range(4):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
