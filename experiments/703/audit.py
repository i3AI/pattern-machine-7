from run import *
from pm7.integrated.r703.unit import features
import copy
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert s.shape==(12,6,64,10) and np.all((s>=0)&(s<=1))
for k,r in enumerate(rows):
    x,perm=data(k)
    assert np.array_equal(perm,r['perm'])
    assert not np.intersect1d(x[:,2],x[:,[0,1,3]]).size
    assert r['order']==list(list(itertools.permutations(range(3)))[k%6])
    tr=x[r['order'],1].reshape(-1,128)
    avg=truth(tr).mean()
    assert np.allclose(r['cost'],s[k].mean(1)) and np.allclose(r['late'],s[k,:,32:].mean(1))
    for h,pair in enumerate(r['data']):
        z=x[h%3,h//3+2]
        for a in pair:
            t,j=a['t'],a['j']
            assert a['history']==z[t,j-7:j+1].tolist()
            assert a['future']==z[t,j+1:j+17].tolist()
            assert a['answer']==a['future'][8:].count(a['future'][0])/8
            p=np.array(a['p'])
            assert np.allclose(p.sum(-1),1) and np.isclose(p[-1,0]@p[-1,1],a['out'][9])
            assert np.isclose(avg,a['out'][8])
        assert np.allclose(s[k,h,:,8],((truth(z)-avg)**2).reshape(64,-1).mean(1))
    n=Net()
    for b in tr[:8]:n.step(b)
    b=tr[8];u=b.copy();u[56:]=(u[56:]+1)%16
    p=copy.deepcopy(n).step(b)[0][:,:,0];q=n.step(u)[0][:,:,0]
    assert np.array_equal(p[:56],q[:56])
    f=list(features(b[None],p[None]));g=list(features(u[None],q[None]))
    for a,c in zip(f,g):assert np.allclose(a[:49],c[:49])
    for a,c in zip(f[:6],features(15-b[None],p[None,:,:,::-1])):assert np.allclose(a,c)
    assert np.allclose(f[0][0],np.array([v@w for i,v in enumerate(p[:8].reshape(16,16)) for w in p[:8].reshape(16,16)[i:]]))
v=s.mean(2)
d=v-v[:,:,:1]
a=np.array(json.loads((here/'estimates.json').read_text()))
idx=np.random.default_rng([703,1]).integers(0,12,(50000,12))
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(6):assert np.allclose(a[i,:,1:3],np.percentile(d[:,i][idx].mean(1),[2.5,97.5],axis=0).T)
print('means',v.mean(0).round(6))
print('lower',a[:,1:,1].round(6))
print('wins',a[:,1:,3].astype(int))
print('late',s[:,:,32:].mean((0,2))[:,[0,1,4,9]].round(6))
for j in (1,4,9):print(j,[np.flatnonzero(u[:,j]<=0).tolist() for u in d.transpose(1,0,2)])
