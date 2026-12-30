from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def design(x):return np.column_stack([x,np.ones(len(x))])
def ridge(x,y):
    a=design(x)
    return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@y)
from pm7.integrated.r584.error import error
prior=json.loads((here.parent/'584'/'results.json').read_text())
for k,r in enumerate(rows[:12]):
    x=source.data(k);other=source.data((k+2)%12);sp=np.array(r['split']);eq(np.sort(sp.ravel()),np.arange(140))
    R=np.linalg.qr(np.random.default_rng([584,k]).normal(size=(140,8)))[0]
    last=[False]*2;loss=[]
    for t,o,lags,_,_ in error(x,R):
        pool=o[:,1];code=o[:,0];delta=code-pool
        outs=np.zeros((32,9,140))
        for i,w in enumerate(sp):
            h=np.setdiff1d(np.arange(140),w)
            v=np.c_[x[:,:56],x[:,w+56]];Y=x[:,h+56]
            C=ridge(v[:t],Y[:t])
            u=v[t:t+32].copy();base=(design(u)@C).clip(0,1)
            u[:,56:]-=delta[:,w]
            adj=(design(u)@C+delta[:,h]).clip(0,1)
            def better(a,b,y):return np.linalg.norm(a-y,axis=1)<np.linalg.norm(b-y,axis=1)
            ok=better(code[:,w],pool[:,w],x[t:t+32,w+56])
            stale=np.r_[last[i],ok[:-1]];last[i]=ok[-1]
            foreign=better(code[:,w],pool[:,w],other[t:t+32,w+56])
            oracle=better(adj,base,Y[t:t+32])
            # Algebraically identical predictions can differ by rounding when correction is zero.
            oracle[~np.any(delta,axis=1)]=False
            flags=np.array(r['flags'][t-96:t-64])[:,i]
            eq(flags,np.stack([ok,stale,foreign,oracle],1))
            use=lambda z:np.where(z[:,None],adj,base)
            outs[:,:,h]=np.stack([use(ok),base,adj,use(stale),use(foreign),use(oracle),np.where(ok[:,None],code[:,h],pool[:,h]),pool[:,h],code[:,h]],1)
        loss.extend(np.mean((outs-x[t:t+32,None,56:])**2,2))
        for e in rows[k+12*((t//1024+k)%2)]['samples']:
            a=e['t']
            if t<=a<t+32:
                eq(e['out'],outs[a-t]);eq(e['votes'],r['flags'][a-96]);eq(e['other'],other[a]);eq(e['past'],x[a-13:a][::-1]);eq(e['actual'],x[a])
    eq(loss,r['loss']);eq(np.array(loss)[:,[8,7]],np.array(prior[k]['loss'])[:,:2])
    for d in (0,1):
        for m,g in enumerate(groups(k,d)):eq(np.array(loss)[g-96].mean(0),rows[k+d*12]['cost'][m])
draws=np.random.default_rng([585,2]).integers(0,12,(50000,12))
for i in range(2):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,6]):
        diff=a-a[:,:,[ref]]
        for m in range(7):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
