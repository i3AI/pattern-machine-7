from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    def old(key):return np.load(here.parent/'764'/f'{key}{k}.npy')
    x,ids=source(k);p=load('pred');q=load('q');a=load('actions');y=load('truth')
    assert not seen.intersection(ids) and len(set(ids))==len(ids);seen.update(ids)
    assert np.array_equal(q,np.random.default_rng([768,k]).random((1440,16)).argsort(1))
    assert np.array_equal(y,x[22403::4]) and np.array_equal(load('prefix'),old('pred')[:,:5])
    prior=load('prior');S=load('stats')
    assert np.array_equal(prior[:-1440],old('priors')[:,0]) and np.allclose(prior[-1440:]+S[:,0].repeat(16,0),load('base'))
    assert (np.diff(np.sort(a,2),axis=2)>0).all() and (a[:,:,:,None]==q[:,None,None,8:]).any(3).all()
    target=y[np.arange(len(y))[:,None],q[:,:4]]
    for i in range(4):
        t=np.arange(len(y))//480;I=(t==i if i<3 else t!=1)
        e=((p[I]-target[I,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,i])
        for o in r['data'][i]:
            j=(o['t']-22403)//4
            assert I[j] and np.allclose(o['x'],x[o['t']-5:o['t']+1]) and np.allclose(o['true'],target[j]) and np.allclose(o['pred'],p[j]) and np.array_equal(o['choice'],a[j])
        assert np.isclose(((p[j,0]-target[j])**2).mean(),e[:,0].max())
    for j in (0,367,480,786,960,1439):
        n=len(prior)-1440+16*(j//16);Y=x[7::4][:n]
        for l in range(6):
            E=Y if l>=4 else Y-prior[:n]
            C=np.cov(E.T)*(n-1)+.5*np.eye(16)
            assert np.allclose(C,S[j//16,18:34] if l>=4 else S[j//16,2:18])
            goal=q[j,4:8] if l==1 else q[j,:4];b=E.mean(0)+(0 if l==5 else prior[-1440+j])
            for step in range(4):
                h=a[j,l,:step]
                V=C-C[:,h]@np.linalg.solve(C[h][:,h],C[h]) if step else C
                opts=np.setdiff1d(q[j,8:],h)
                score=np.diag(V) if l==2 else (V[goal]**2).sum(0)/np.diag(V).clip(1e-12)
                if l!=3:assert np.isclose(score[a[j,l,step]],score[opts].max())
            if l==4:C=np.cov((Y-prior[:n]).T)*(n-1)+.5*np.eye(16)
            h=a[j,l];b=Y.mean(0) if l==5 else prior[-1440+j]+(Y-prior[:n]).mean(0)
            assert np.allclose((b+C[:,h]@np.linalg.solve(C[h][:,h],y[j,h]-b[h]))[q[j,:4]].clip(0,1),p[j,l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([768,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[[1,3],:,1:4].round(6))
for i in [1,3]:
    for j in range(1,6):print(i,j,np.flatnonzero(d[:,i,j]<=0))
