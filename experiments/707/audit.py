from run import *
from pm7.integrated.r707.unit import state,message
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
old=np.load(here.parent/'706/scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
assert s.shape==(12,2,2,2,128,2,8)
for l,j in enumerate([2,6]):
    assert np.allclose(s[:,l,:,:,:,:,3],old[:,:,:,:,3:1:-1,j],atol=1e-10,rtol=0)
for k,row in enumerate(rows):
    for name,v,idx in [('cost',1,slice(None)),('first',0,slice(None)),('early',1,slice(16)),('late',1,slice(64,None))]:
        assert np.allclose(row[name],s[k,:,:,v,idx].mean(2).reshape(8,8))
    Y=streams(k)
    for m,pair in enumerate(row['data']):
        for a0 in pair:
            h,x,_,z=Y[m%2][0].reshape(2,128,34,4,8)[1,a0['t'],a0['j']]
            assert np.allclose(a0['h'],h) and np.allclose(a0['z'],z)
            assert np.isclose(a0['target'],(z-h)@a0['g'])
            assert a0['j']>=26
            assert np.allclose(a0['seen'],np.where(np.array(a0['ix'])>=0,-np.roll(x,3)[a0['ix']],0))
            assert a0['ix'][0]==abs(np.array(a0['slow'])*a0['sd']).argmax()
            assert a0['ix'][6]==abs(np.roll(a0['slow'],1)*a0['sd']).argmax()
    net=Model()
    r=np.random.default_rng(k)
    U=[];V=[]
    for b in Y[0][0].reshape(-1,34,4,8)[:22]:
        h,x,_,z=b[:26].transpose(1,0,2)
        t=state(net.smooth,h)
        j=r.integers(0,8,26)
        g=r.normal(size=(26,8))
        seen=x[np.arange(26),j]
        u=message(t)[j]*(seen-t[1][np.arange(26),j])[:,None]
        U.extend(u);V.extend(z-t[0])
        out,beta,_=net.issue(h,g,0)
        for d in out:
            fake=r.normal(size=x.shape)
            if d[0][0]>=0:fake[np.arange(26),d[0]]=x[np.arange(26),d[0]]
            assert np.array_equal(answer(d,x),answer(d,fake))
        net.update(h,j,seen,z,0)
        assert net.cum.s[:,0,0].sum()==len(U)
    assert np.allclose(np.array(U).T@U+np.eye(9),net.a)
    assert np.allclose(np.array(U).T@V,net.b)
    assert net.win.s[:,0,0].sum()==16*26
v=s[:,:,:,1].mean(3).reshape(12,8,8)
idx=np.random.default_rng([707,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(8):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    if i%2==0:print(i,'lost to Smooth/NoRead',*[np.where(d[:,i,j]<=0)[0].tolist() for j in (1,5)])
print('means',v.mean(0).round(6),'lower',a[::2,1:,1].round(6))
for j in [1,2,7]:
    print('lower savings vs NoRead/Cumulative',j,*[np.quantile((v[:,::2,l]-v[:,::2,j])[idx].mean(1),.025,0).round(6) for l in (5,3)])
print('early late',*[s[:,:,:,1,t,0].mean((0,3)).reshape(4,8)[:,[0,1,5]].round(5) for t in [slice(16),slice(64,None)]])
