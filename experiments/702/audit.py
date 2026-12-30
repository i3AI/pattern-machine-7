from run import *
from pm7.integrated.r702.unit import predict,encode
import copy
r=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
old=np.load(here.parent/'701/scores.npy').reshape(12,3,2,32,4,2,8).mean(4)
assert np.allclose(s[...,5],old[...,0],atol=1e-12,rtol=0)
assert np.allclose(s[:,:,1,:,:,8],old[:,:,1,:,:,7],atol=1e-12,rtol=0)
for k,row in enumerate(r):
    x=data(k)
    a,b=np.array(row['trace']).transpose(1,0,2)
    assert np.array_equal(a[1:,:3],b[:-1,:3]) and np.array_equal(a[1:,4],b[:-1,4])
    assert np.array_equal(a[:,0],b[:,3]) and np.array_equal(a[:,0],a[:,3])
    assert np.array_equal(b[:,2],np.random.default_rng([702,k]).integers(4,size=192))
    assert np.array_equal(a[:,7],np.repeat(row['order']*2,32)) and np.array_equal(a[:,7],b[:,7])
    assert np.allclose(row['full'],s[k].mean(2))
    assert np.allclose(row['early'],s[k,:,1,:4].mean(1))
    assert np.allclose(row['late'],s[k,:,1,16:].mean(1))
    for i in range(3):
        for d in row['data'][i]:
            q=d['t']*512+d['j']
            f=x[i,1].ravel()
            assert d['history']==f[q-31:q+1].tolist() if q>=31 else True
            assert d['future']==f[q+1:q+17].tolist()
            assert np.allclose(d['y'][0],np.eye(16)[f[q+1]])
            assert np.allclose(d['y'][1],np.bincount(f[q+9:q+17],minlength=16)/8)
            assert np.allclose(np.sum(d['p'],axis=-1),1)
    net=System(k)
    for t in range(4):net.step(x[0,0,t*4:t*4+4],0,t)
    u=x[0,0,16:20]
    z=u.copy();z[0,57:]=15-z[0,57:];z[1:]=15-z[1:]
    m=copy.deepcopy(net)
    p,y,log=m.step(u,1,4)
    q,_,alt=net.step(z,1,4)
    assert np.allclose(p[:57],q[:57]) and log[0]==alt[0]
    fast=copy.deepcopy(m.banks[7][1])
    val=predict(fast,np.tile(encode(fast.hist,u[0]),(4,1)))[:112]
    assert np.allclose(val,fast.step(u[0])[0][:,:,0])
v=s[:,:,1].mean(2).reshape(12,6,9)
assert np.allclose(v,[row['cost'] for row in r])
idx=np.random.default_rng([702,1]).integers(0,12,(50000,12))
a=np.array(json.loads((here/'estimates.json').read_text()))
d=v-v[:,:,:1]
for i in range(6):
    assert np.allclose(np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T,a[i,:,1:3])
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
print('Full',v.mean(0).round(5))
print('lower savings vs others, Label adjusted for margin',np.c_[a[:,1:7,1],a[:,7,1]+.05*v[:,:,7].mean(0),a[:,8,1]].round(5))
print('wins',a[:,:,3].astype(int))
for j in (0,1,4):
 print('method',j)
 for l in (5,8,6,2,7):
    u=v[:,:,l]-v[:,:,j]
    print(l,(np.quantile(u[idx].mean(1),.025,axis=0)+(.05*v[:,:,7].mean(0) if l==7 else 0)).round(5))
 print('occupied',[(len(set(np.array(row['trace'])[:,1,j]))) for row in r])
for w in [slice(0,4),slice(16,None)]:
 print('period',s[:,:,1,w].mean((0,2)).reshape(6,9)[:,[0,1,5,8]].round(4))
