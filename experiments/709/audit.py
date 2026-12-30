from run import *
from pm7.integrated.r707.unit import message
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
assert s.shape==(12,2,2,128,3,8)
for k,row in enumerate(rows):
    for name,v,idx in [('cost',1,slice(None)),('first',0,slice(None)),('early',1,slice(16)),('late',1,slice(64,None))]:
        assert np.allclose(row[name],s[k,:,v,idx].mean(1).reshape(6,8))
    Y=streams(k)
    for i,pair in enumerate(row['data']):
        for d in pair:
            t,q=d['t'],d['j']
            h,x,_,z=Y[i][0].reshape(2,128,34,4,8)[1,t].transpose(1,0,2)
            assert q<8 and np.allclose(d['y'],np.r_[z[q],z[q+4:q+8].mean(0)])
            assert np.allclose(d['target'],np.array(d['g'])@(z[q]-h[q]))
            ix=np.array(d['ix'])
            assert np.allclose(d['seen'],np.where(ix>=0,-np.roll(x[q],3)[ix],0))
            assert np.allclose(d['pred'],np.einsum('ghi,gi->gh',np.array(d['p'])[:,:,:8]-h[q],d['g']))
            assert np.array_equal(ix[:,5],ix[::-1,0])
    net=Net()
    rng=np.random.default_rng([709,k,3])
    raw=[]
    for t,b in enumerate(Y[0][0].reshape(-1,34,4,8)[:20]):
        h,x,_,z=b.transpose(1,0,2)
        g=rng.normal(size=(8,2,8))
        j=rng.integers(0,8,26)
        alt=copy.deepcopy(net)
        f=h.copy();f[6:]+=rng.normal(size=f[6:].shape)
        ix,c,u,m=offer=net.issue(h,g)
        other=alt.issue(f,g)
        assert np.array_equal(ix[:6],other[0][:6])
        for r1,r2 in zip(c,other[1]):assert np.allclose(r1[:6],r2[:6])
        for y1,y2 in zip(m,other[3]):assert np.allclose(y1[0][:6],y2[0][:6]) and np.allclose(y1[1][:6],y2[1][:6])
        raw.extend(h)
        for l in range(34):
            end=((t*34+l+1)//4)*4
            assert np.allclose(c[2][l],np.mean(raw[end-4:end],axis=0) if end else 0)
        for l,(b0,e,w) in enumerate(m):
            for q in [0,7]:
                for idx in range(8):
                    design=np.r_[message(u)[idx],np.outer(np.eye(8)[idx],c[l][q]).ravel()]
                    assert np.allclose(design@w,e[q,idx])
                assert np.array_equal(ix[q,:,l],abs((g[q]@e[q,:,:8].T)*u[3]).argmax(1))
        def labels(v):return np.column_stack([v[:27],np.stack([v[l+4:l+8].mean(0) for l in range(27)])])
        twin=copy.deepcopy(net)
        fake=rng.normal(size=x.shape);fake[np.arange(8,34),j]=x[np.arange(8,34),j]
        zz=z.copy();zz[:8]*=-1
        for obj,xx,y in [(net,x,z),(twin,fake,zz)]:obj.learn(h,j,xx[np.arange(8,34),j],y,labels(y),offer)
        assert np.allclose(net.m.s,twin.m.s)
        for p,q in zip(net.readers,twin.readers):
            assert np.array_equal(p.b,q.b) and np.array_equal(p.base.w,q.base.w)
v=s[:,:,1].mean(2).reshape(12,6,8)
idx=np.random.default_rng([709,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(6):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    if i%3!=1:print(i,[(j,np.where(d[:,i,j]<=0)[0].tolist()) for j in ([2,5,6,7] if i%3==0 else [1,3,4])])
print('means',v.mean(0).round(6),'lower',a[:,:,1].round(6))
print('near retention',a[1::3,4,1]+.02*v[:,1::3,4].mean(0))
print('requests',np.mean([r['change'] for r in rows],0))
print('early late',*[s[:,:,1,t].mean((0,2)).reshape(6,8)[:,[0,4,7]].round(5) for t in [slice(16),slice(64,None)]])
