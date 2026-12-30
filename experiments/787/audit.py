from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
recover=[]
for k,r in enumerate(rows):
    short,i,j,x,z=world(k);g=j*36+i[P[j,0]]*6+i[P[j,1]]
    assert np.all(short!=i)
    v=pairs(x)
    L=select(v[:-1,0],short)*select(v[1:,1],short)
    U=select(v[:-4,0],i)*select(v[4:,1],i)
    assert np.max(abs(L.mean(0)-.88))<.02 and np.max(abs(U.mean(0)))<.02
    D=U[:,P[j]].prod(1)
    assert abs(D[:8192].mean())<.05 and abs(D[8192:].mean()-.8)<.02
    st=np.load(here/f'state{k}.npy')
    recover.append(st[:,:,4]==g)
    b=np.load(here/f'raw{k}.npy')
    assert (b[::2,:,[0,1,2,3,6]]==b[::2,:,:1]).all() and (b[:,:,5]==0).all()
    assert (abs(b[:,:,:7])<=1).all()
    for l,c in enumerate(b):
        h=[1,4][l%2];y=z[np.arange(4096)+h,1].reshape(4096,16)
        assert np.array_equal(c[:,7],y[np.arange(4096),c[:,8].astype(int)])
        e=(c[:,:7]-c[:,7:8])**2
        assert np.allclose(e.mean(0),s[k,l])
        for obs,t in zip(r['data'][l],[0,e[:,0].argmax()]):
            assert obs['t']==t and np.array_equal(c[t,:7],obs['pred'])
            assert np.array_equal([obs['true']]+obs['given'],y[t,obs['a']])
            for m,v in enumerate(np.array(obs['x'])):
                if m==5:continue
                assert (abs(v.reshape(4,4)).sum(1)==3).all()
                source=z[(t+2048*(m==4))%4096,0].ravel()
                assert np.array_equal(v[v!=0],source[v!=0])
print('recovery out of 12 per model',np.array(recover).sum(0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([787,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[-2:,1:,1:3].round(5))
for i in [4,5]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,7)])
