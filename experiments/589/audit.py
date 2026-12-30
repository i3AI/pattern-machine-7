from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def replay(x,y,R,test,mode=0):
    comp=[];train=[]
    for j in range(2):
        if mode in [1,3]:P=np.eye(12)[:,:12 if mode==1 else 4]
        else:
            b=x[:,1-j]@R[1-j]
            if mode==2:b=np.roll(b,1,axis=0);b[0]=0
            target=np.einsum('bi,bj->bij',y,b).reshape(len(x),-1)
            P=np.linalg.svd(solve(x[:,j],target),full_matrices=False)[0][:,:4]
        comp.append(test[:,j]@P);train.append(x[-512:,j]@P)
    h=np.stack(comp,axis=1)
    return lift(h)@solve(lift(np.stack(train,axis=1)),y[-512:]),h
for k in range(12):
    x,mid,truth,Y,y,R,D,g=world(k)
    past=np.empty_like(Y)
    for t in range(1024,16384,512):
        a=np.arange(t-6+1)
        for j in [0,1]:
            v=x[:,j*2:j*2+2]
            past[t:t+512,j]=replay(v[a],Y[a,j],R[j],v[t:t+512])[0]
    Ytest=truth[-2048:].reshape(128,16,4);test=x[-2048:]
    for r in rows[k::12]:
        t=r['n'];a=np.arange(t-6+1);b=np.arange(1024,t-18+1)
        q=[]
        for j in [0,1]:
            v=x[:,j*2:j*2+2]
            q.append(replay(v[a],Y[a,j],R[j],v[-2048:]))
        lower=np.stack([v[0] for v in q],1)
        eq(r['local'],[np.mean((lower-mid[-2048:])**2,(0,2)),np.mean(mid[-2048:]**2,(0,2))])
        high=[replay(past[b],y[b],R[2],lower,j) for j in range(4)]
        high.append(replay(mid[b],y[b],R[2],mid[-2048:]))
        pred=[v[0] for v in high[:4]]
        ids=np.r_[b[-512:],np.arange(16384,len(x))]
        for f in [lift(x[ids].reshape(-1,2,24)),np.einsum('bjd,jdf->bjf',x[ids],D).prod(1)]:
            pred.append(f[512:]@solve(f[:512],y[b[-512:]]))
        pred=np.stack(pred+[high[-1][0],truth[-2048:]],1).reshape(128,16,8,4).transpose(0,2,1,3)
        pick=np.linalg.norm(pred-g[:,None,None],axis=3).argmin(2)
        eq(pick,r['choices'])
        dist=((Ytest-g[:,None])**2).mean(2);reg=dist[np.arange(128)[:,None],pick]-dist.min(1)[:,None]
        err=((pred-Ytest[:,None])**2).mean((2,3))
        eq(reg,r['reg']);eq(err,r['error']);eq(r['cost'],[reg.mean(0),err.mean(0)])
        for e in r['samples']:
            i=e['t'];v=slice(i*16,i*16+16)
            eq(pred[i],e['preds']);eq(e['choices'],pick[i]);eq(e['regret'],reg[i]);eq(e['actual'],Ytest[i]);eq(e['goal'],g[i]);eq(e['early'],lower[v]);eq(e['target'],mid[-2048:][v]);eq(e['inputs'],test[v])
            for name,data in [('lower',q),('codes',high)]:
                for j,z in enumerate(data):eq(np.linalg.norm(e[name][j],axis=-1),np.linalg.norm(z[1][v],axis=-1))
draws=np.random.default_rng([589,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,6]):
        diff=a-a[:,:,[ref]]
        for m in range(2):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
