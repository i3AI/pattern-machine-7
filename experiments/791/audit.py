from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    x,num=source(k);ids.extend(num);fixed,opt,q=config(k)
    a=np.load(here/f'a{k}.npy');raw=np.load(here/f'raw{k}.npy')
    assert (a[:,:,:,:,None]==opt[:,None,:,None,:]).any(-1).all()
    assert (np.diff(np.sort(a,3),axis=3)>0).all()
    assert (a[::4]==opt[::4,None,:,:4]).all() and (a[:,1]==opt[:,:,:4]).all()
    for l,b in enumerate(raw):
        d=l%2;I=np.array([i for i in range(896) if i%4==3 and i%64<60]);t=d*4480+3584+I
        A=b[:,:,:4].astype(int);Q=q[d,I]
        assert (A[:,:,:,None]==Q[:,None,None,8:]).any(-1).all()
        assert (np.diff(np.sort(A,2),axis=2)>0).all()
        for j in range(2):
            Y=x[t[:,None]+4*j,Q[:,:4]];p=b[:,:,4+j*4:8+j*4]
            e=((p-Y[:,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,l*2+j])
            for obs,i in zip(r['data'][l*2+j],[0,e[:,0].argmax()]):
                assert np.array_equal(obs['pred'],p[i]) and np.array_equal(obs['true'],Y[i])
                assert np.array_equal(obs['values'],x[t[i],A[i]])
assert len(set(ids))==11520
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([791,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print(v.mean(0).round(6));print(a[4:,1:,1:3].round(6))
for j in range(4):
    print(j,np.flatnonzero(d[:,4+j,1]<=0),np.flatnonzero(d[:,4+j,5]<=0),np.quantile((s[:,4+j,0]-s[:,j,0])[idx].mean(1),[.025,.975]))
