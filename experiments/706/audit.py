from run import *
from pm7.integrated.r706.unit import residual
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
assert s.shape==(12,2,2,128,4,8)
for k,row in enumerate(rows):
    counts=np.array(row['counts'])
    assert (counts[:,:,:7].sum(-1)==26*128).all() and not counts[:,:,7].any()
    for name,v,idx in [('cost',1,slice(None)),('first',0,slice(None)),('early',1,slice(16)),('late',1,slice(64,None))]:
        assert np.allclose(row[name],s[k,:,v,idx].mean(1).reshape(8,8))
    Y=streams(k)
    basis=np.linalg.qr(np.random.default_rng([706,k,0]).normal(size=(8,8)))[0]
    for i in range(2):
        records=Y[i][0].reshape(2,128,34,4,8)[1]
        for m,pair in enumerate(row['data'][i]):
            for ex in pair:
                t,j=ex['t'],ex['j']
                assert (j>=26)==bool(m)
                assert np.allclose(np.array(ex['g'])@basis[:,0:4] if m else np.array(ex['g'])@basis[:,4:],0)
                h,x,_,z=records[t,j]
                assert np.isclose((z-h)@ex['g'],ex['target'])
                assert np.allclose(-np.roll(x,3)[ex['ix'][:7]],ex['seen'][:7])
                assert ex['ix'][0]==(np.array(ex['value'])+(0 if m else np.array(ex['bonus']))).argmax()
                assert ex['ix'][7]==-1
    r=np.random.default_rng(k)
    mem=Memory()
    for b in Y[0][0].reshape(-1,34,4,8)[:25]:
        h,x,_,z=b.transpose(1,0,2)
        g=r.normal(size=(34,8))
        u=r.integers(0,8,34);coin=r.random(34)
        offer=mem.offer(h,g,k%6,u,coin)
        j=offer[0]
        fake=r.normal(size=x.shape)
        fake[np.arange(26),j[:26]]=x[np.arange(26),j[:26]]
        g[26:]*=-1
        alt=mem.offer(h,g,k%6,u,coin)
        assert np.array_equal(j[:26],alt[0][:26])
        assert np.allclose(forecast(offer,measure(x,j))[:26],forecast(alt,measure(fake,alt[0]))[:26])
        net=copy.deepcopy(mem)
        mem.learn(h[:26],j[:26],measure(x,j)[:26],z[:26])
        net.learn(h[:26],alt[0][:26],measure(fake,alt[0])[:26],z[:26])
        assert np.array_equal(mem.s,net.s) and np.array_equal(mem.all,net.all)
    assert mem.s[:,0,0].sum()==mem.all[0,0]==650
    for v in mem.s:
        w,c=residual(v)
        assert np.allclose(c,v[9:,9:]-w.T@v[:9,9:])
v=s[:,:,1].mean(2).reshape(12,8,8)
idx=np.random.default_rng([706,2]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(8):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    if i%2==0:print(i,'lost to greedy',np.where(d[:,i,1]<=0)[0])
print('means',v.mean(0).round(6),'lower',a[::2,1:,1].round(6))
print('current margin',a[::4,1,1]+.01*v[:,::4,1].mean(0))
for j in [0,2,3,4,5,6]:
    print('method',j,'probe lower vs greedy/base',*[np.quantile((v[:,2::4,l]-v[:,2::4,j])[idx].mean(1),.025,0).round(6) for l in (1,7)])
print('missed on returns',(np.stack([r['counts'] for r in rows])[:,:,1]==0).sum(3).mean(0))
print('early and late probes',*[s[:,:,1,t,2].mean((0,2)).round(6) for t in [slice(16),slice(64,None)]])
