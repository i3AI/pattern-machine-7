from run import *
from pm7.integrated.r701.unit import encode
import copy
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert s.shape==(12,3,2,128,2,8)
assert np.allclose(s[:,:,0,:,:,6],s[:,:,0,:,:,7])
assert np.allclose(s[:,:,1,0,0,7],15/16)
for k,r in enumerate(rows):
    x=data(k)
    assert sorted(r['order'])==[0,1,2]
    first=r['order'][0]
    assert np.allclose(s[k,first,0,:,:,0],s[k,first,0,:,:,6])
    assert np.allclose(r['full'],s[k].mean(2))
    assert np.allclose(r['cost'],s[k,:,1,:16].mean(1).reshape(6,8))
    for i in range(3):
        for a in r['data'][i]:
            t,j=a['t'],a['j']
            b=x[i,1,t]
            assert a['future']==b[j+1:j+17].tolist()
            assert np.allclose(a['y'][0],np.eye(16)[b[j+1]])
            assert np.allclose(a['y'][1],np.bincount(b[j+9:j+17],minlength=16)/8)
            assert np.allclose(np.sum(a['p'],axis=-1),1)
            prev=x[i,1,t-1] if t else x[r['order'][r['order'].index(i)-1],int(r['order'].index(i)>0),-1]
            assert a['history']==np.r_[prev[-32:],b][j+1:j+33].tolist()
    net=Net()
    for b in x[first,0,:8]:net.step(b)
    b=x[first,0,8];z=b.copy();z[47:]=15-z[47:]
    keys=encode(net.hist,b)
    for j in range(112):
        for h in range(6):
            u=0
            for v in np.r_[net.hist,b][j+33-2**h:j+33]:u=(17*u+v+1)%8191
            assert u==keys[j,h]
    q=copy.deepcopy(net).step(b)[0]
    assert np.array_equal(q[:47],net.step(z)[0][:47])
v=s[:,:,1,:16].mean(2).reshape(12,6,8)
d=v-v[:,:,:1]
m=v.mean(0)
a=np.array(json.loads((here/'estimates.json').read_text()))
assert np.allclose(a[:,:,0],d.mean(0))
assert np.array_equal(a[:,:,3],(d>0).sum(0))
g=np.random.default_rng([701,1])
for i in range(6):
    idx=g.integers(0,12,(50000,12)) if not i else idx
    assert np.allclose(np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T,a[i,:,1:3])
print('Early return',m.round(5))
print('lower savings Local Fresh Equal Count; retention margin',np.c_[a[:,[1,7,2,3],1],.02*m[:,6]+a[:,6,1]].round(6))
print('full return means',s[:,:,1].mean((0,2)).reshape(6,8).round(5))
for i in range(6):print(i,[(j,np.where(d[:,i,j]<=0)[0].tolist()) for j in (1,7,2,3)])
print('gains',np.mean([r['gains'] for r in rows],0).round(3))
