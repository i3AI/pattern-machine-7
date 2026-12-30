from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
for r in rows:
    k,D,n=r['seed'],r['D'],r['n']
    x,y,R,G,v,Y,g=world(k,D);x=x[:n];y=y[:n]
    eq(R.transpose(0,2,1)@R,np.stack([np.eye(8)]*2))
    P=[]
    for m in range(3):
        U=[]
        for j in range(2):
            a=x[:,j];b=x[:,1-j]@R[1-j]
            if m==1:b=np.ones((n,1))
            if m==2:b=np.roll(b,1,axis=0);b[0]=0
            H=np.zeros((D,b.shape[1]*4));C=np.eye(D)*1.1
            for t in range(0,n,512):
                sl=slice(t,t+512);C+=a[sl].T@a[sl]
                H+=a[sl].T@np.einsum('bi,bj->bij',y[sl],b[sl]).reshape(512,-1)
            U.append(np.linalg.svd(np.linalg.solve(C,H),full_matrices=False)[0][:,:4])
        P.append(np.stack(U))
    P.extend([np.stack([np.eye(D)[:,:4]]*2),G])
    if D==12:
        W=solve(lift(x),y)
        P.append(np.stack([np.linalg.svd(np.c_[W[12*j:12*j+12],np.moveaxis(W[24:].reshape(12,12,4),j,0).reshape(12,-1)],full_matrices=False)[0][:,:4] for j in (0,1)]))
    pred=[]
    for i,B in enumerate(P):
        eq(np.sum((B.transpose(0,2,1)@G)**2,(1,2))/4,r['angles'][i])
        def enc(z):return np.stack([z[:,j]@B[j] for j in (0,1)],1)
        w=solve(lift(enc(x[-512:])),y[-512:])
        z=enc(v);pred.append((lift(z)@w).reshape(128,16,4))
        for e in r['samples']:
            q=e['t'];eq(e['inputs'],v[16*q:16*q+16]);eq(e['goal'],g[q]);eq(e['actual'],Y[q])
            eq(np.linalg.norm(e['codes'][i],axis=2),np.linalg.norm(z[16*q:16*q+16],axis=2))
    pred=np.stack(pred+[Y],1)
    pick=np.linalg.norm(pred-g[:,None,None],axis=3).argmin(2)
    eq(pick,r['choices'])
    dist=((Y-g[:,None])**2).mean(2);reg=dist[np.arange(128)[:,None],pick]-dist.min(1)[:,None]
    err=((pred-Y[:,None])**2).mean((2,3))
    eq(reg,r['reg']);eq(err,r['error']);eq(r['cost'],[reg.mean(0),err.mean(0)])
    for e in r['samples']:
        q=e['t'];eq(pred[q],e['preds']);eq(e['choices'],pick[q]);eq(e['regret'],reg[q])
draws=np.random.default_rng([588,2]).integers(0,12,(50000,12))
for i in range(4):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,4]):
        diff=a-a[:,:,[ref]]
        for m in range(2):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
