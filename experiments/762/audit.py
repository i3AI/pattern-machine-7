from run import *
from pm7.integrated.r761.unit import lower
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    def old(key):return np.load(here.parent/'761'/f'{key}{k}.npy')
    x,ids=source(k);practice=load('practice')
    assert np.array_equal(ids,load('ids')) and len(set(ids))==1024 and not seen.intersection(ids)
    seen.update(ids)
    assert np.array_equal(ids[:768],old('ids')[:768]) and not np.intersect1d(ids[768:],old('ids')).size
    assert np.array_equal(practice,old('pred')[:768])
    if k==0:
        coef=[]
        for h in range(2):
            batches=[inputs(a,lower(a),p,h) for a,p in zip(x[:768],practice)]
            B=[]
            for group in zip(*batches):
                A=np.vstack(group).reshape(768*154,-1)
                B.append(np.linalg.solve(A.T@A+.5*np.eye(A.shape[1]),A.T@x[:768,2+h:13+h].ravel()))
            coef.append(B)
    for j,X in enumerate([x[768:],x[768:].transpose(0,2,1)]):
        p=load(f'pred{j}_');f=load(f'fast{j}_');core=load(f'core{j}_')
        assert np.array_equal(p[:,:,:,0],core[:,:,:,0]) and p.min()>=0 and p.max()<=1
        for h in range(2):
            i=2*j+h;Y=X[:,2+h:13+h]
            e=((p[:,:,h]-Y[:,:,None])**2).mean(-1)
            assert np.allclose(e.mean((0,1)),s[k,i])
            for o in r['data'][i]:
                a,t=o['i'],o['t'];assert np.allclose(p[a,t,h],o['pred']) and np.allclose(Y[a,t],o['true']) and np.allclose(o['x'],X[a])
            assert np.isclose(e[a,t,0],e[:,:,0].max())
            if k==0:
                for a,L in enumerate(X):
                    for q,(A,B) in enumerate(zip(inputs(L,f[a],core[a],h),coef[h])):
                        assert np.allclose((A@B).clip(0,1),p[a,:,h,q+1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([762,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for b,c in [(3,2),(3,4),(2,1),(0,2)]:
    diff=v[:,:,c]-v[:,:,b]
    print(b,c,np.quantile(diff[idx].mean(1),[.025,.975],0).round(6))
    for i in (1,3):print(i,np.flatnonzero(diff[:,i]<=0))
