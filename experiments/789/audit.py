from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');recovery=[]
for k,r in enumerate(rows):
    x,_=source(k)
    pr=np.load(here/f'prefix{k}.npy')
    for tag,b in [('a',pr[:,:4]),('p',pr[:,4:])]:
        assert np.array_equal(np.load(here.parent/f'783/{tag}{k}.npy')[:8960,3],b)
    raw=np.load(here/f'raw{k}.npy');maps=np.load(here/f'maps{k}.npy')
    assert (np.sort(maps,2)==np.arange(16)).all()
    recovery.append((maps[:,:2]==maps[:,3:4]).mean(2))
    for l,L in enumerate([512,2048]*2):
        j=l//2;w,cal,q=config(k,j)
        assert np.array_equal(w,maps[l,3])
        z=x[(j+2)*4480:(j+3)*4480][:,w]
        A=pr[j*4480:(j+1)*4480,:4].astype(int);C=cal[:L]
        assert np.array_equal(maps[l,:2],match(moments(A,x[j*4480+np.arange(4480)[:,None],A]),moments(C,z[np.arange(L)[:,None],C])))
        t=np.arange(L,L+1024);y=z[t[:,None],q[t,:4]]
        a=raw[l,:,:,:4].astype(int);p=raw[l,:,:,4:]
        assert (a[:,:,:,None]==q[t,None,None,8:]).any(-1).all() and (np.diff(np.sort(a,2),axis=2)>0).all()
        e=((p-y[:,None])**2).mean(2)
        for j,(lo,hi) in enumerate([(0,256),(256,1024)]):
            assert np.allclose(e[lo:hi].mean(0),s[k,l*2+j])
            for ex,i in zip(r['data'][2*l+j],[lo,lo+e[lo:hi,0].argmax()]):
                assert ex['t']==t[i] and np.array_equal(ex['pred'],p[i]) and np.array_equal(ex['true'],y[i])
                assert np.array_equal(ex['values'],z[t[i],a[i]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([789,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print('address',np.mean(recovery,0));print(v.mean(0).round(5));print(a[:,1:,1].round(5))
for i in [2,3,6,7]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,4]], np.quantile((v[:,i,4]-v[:,i,3])[idx].mean(1),[.025,.975]))
