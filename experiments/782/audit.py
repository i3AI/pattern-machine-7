from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    x,num=source(k);ids.extend(num)
    p=np.load(here/f'p{k}.npy');a=np.load(here/f'a{k}.npy')
    perm=np.random.default_rng([782,k]).random(x.shape).argsort(1)
    q=perm[7::8]
    assert (np.diff(np.sort(a,2),axis=2)>0).all()
    assert (a[:,:,:,None]==q[:,None,None,8:]).any(-1).all()
    assert (a[:,0:1]==a[:,5:]).all() and (a[:,2]==q[:,8:12]).all()
    y=np.take_along_axis(x[7::8],q[:,:4],1)
    assert ((0<=p)&(p<=1)).all()
    for j in range(5):
        I=np.arange(560*j+280,560*j+560)
        e=((p[I]-y[I,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,j])
        for b,i in zip(r['data'][j],[I[0],I[e[:,0].argmax()]]):
            t=i*8+7
            assert b['t']==t and np.array_equal(b['pred'],p[i]) and np.array_equal(b['true'],y[i])
            assert np.array_equal(x[t,a[i]],b['values']) and np.array_equal(a[i],b['a'])
            assert np.array_equal(b['x'],np.where(perm[t-7:t].argsort(1)<8,x[t-7:t],-1))
assert len(set(ids))==12*960
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([782,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[:,1:,1].round(5))
for i in [2,3,4]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,7)])
