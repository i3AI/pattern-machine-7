from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    x,num=source(k);ids.extend(num)
    p=np.load(here/f'p{k}.npy');a=np.load(here/f'a{k}.npy')
    perm=np.random.default_rng([784,k]).random(x.shape).argsort(1)
    q=perm
    assert (np.diff(np.sort(a,2),axis=2)>0).all()
    assert (a[:,:,:,None]==q[:,None,None,8:]).any(-1).all()
    route=np.load(here/f'routes{k}.npy')
    assert (route[:2,:3]==[[0,0,0],[1,1,1]]).all()
    assert (route[:,3:]==0).all()
    assert np.array_equal(route[2:,2],np.random.default_rng([784,k,1]).integers(2,size=349)[1:])
    mean=x[np.arange(len(x))[:,None],a[:,1]].reshape(350,-1).mean(1)
    for t in range(1,349):
        avg=[mean[:t+1][route[:t+1,1]==z].mean() for z in range(2)]
        if abs(sum(avg)-2*mean[t])>1e-9:assert np.argmin(abs(avg-mean[t]))==route[t+1,1]
    assert np.array_equal(p[:4480,3],p[:4480,4])
    I=np.arange(len(x))//64%4==0
    assert (a[I]==q[I,None,8:12]).all()
    y=np.take_along_axis(x,q[:,:4],1)
    assert ((0<=p)&(p<=1)).all()
    for j,l in enumerate(list(range(5))*2):
        I=l*4480+(np.arange(2240,4480) if j<5 else np.arange(512))
        e=((p[I]-y[I,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,j])
        for b,i in zip(r['data'][j],[I[0],I[e[:,0].argmax()]]):
            assert b['slot']==route[i//64].tolist() and b['t']==i and np.array_equal(b['pred'],p[i]) and np.array_equal(b['true'],y[i])
            assert np.array_equal(x[i,a[i]],b['values']) and np.array_equal(a[i],b['a'])
            for h in range(5):
                for t,z in enumerate(b['x'][h],i-7):
                    if t<0 or (h==4 and t<l*4480):assert max(z)==-1
                    else:assert np.array_equal(np.array(z)[a[t,h]],x[t,a[t,h]])
assert len(set(ids))==12*960
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([784,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)

print(v.mean(0).round(5))
route=np.stack([np.load(here/f'routes{k}.npy') for k in range(12)]).reshape(12,5,70,5).mean(2)
for j in (0,1):
    print('route',j,route[:,:,j].round(2))
    for i in [2,3,4,7,8,9]:
        D=v[:,i]-v[:,i,j:j+1]
        print(i,np.quantile(D[idx].mean(1),[.025,.975],0).T.round(5).tolist(),[np.flatnonzero(D[:,z]<=0).tolist() for z in [3,4]])
