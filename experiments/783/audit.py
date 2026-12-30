from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    x,num=source(k);ids.extend(num)
    p=np.load(here/f'p{k}.npy');a=np.load(here/f'a{k}.npy')
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    q=perm
    assert (np.diff(np.sort(a,2),axis=2)>0).all()
    assert (a[:,:,:,None]==q[:,None,None,8:]).any(-1).all()
    assert (a[:4480,0]==a[:4480,4]).all() and (a[:,2]==q[:,8:12]).all()
    assert (a[np.arange(len(a))//64%4==0,3]==a[np.arange(len(a))//64%4==0,2]).all()
    assert np.array_equal(p[:4480,0],p[:4480,4])
    y=np.take_along_axis(x,q[:,:4],1)
    assert ((0<=p)&(p<=1)).all()
    for j,l in enumerate([0,1,2,3,4,2,3,4]):
        I=l*4480+(np.arange(2240,4480) if j<5 else np.arange(512))
        e=((p[I]-y[I,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,j])
        for b,i in zip(r['data'][j],[I[0],I[e[:,0].argmax()]]):
            assert b['t']==i and np.array_equal(b['pred'],p[i]) and np.array_equal(b['true'],y[i])
            assert np.array_equal(x[i,a[i]],b['values']) and np.array_equal(a[i],b['a'])
            for h in range(5):
                for t,z in enumerate(b['x'][h],i-7):
                    if h==4 and t<l*4480:assert max(z)==-1
                    else:assert np.array_equal(np.array(z)[a[t,h]],x[t,a[t,h]])
assert len(set(ids))==12*960
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([783,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5));print(a[:,1:,1:3].round(5))
for i in range(2,8):
    print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in ([1,2] if i<5 else [4])])
    if i<5:print('Mix vs decoy and random', np.quantile((v[:,i,1:3]-v[:,i,3:4])[idx].mean(1),[.025,.975],axis=0))
