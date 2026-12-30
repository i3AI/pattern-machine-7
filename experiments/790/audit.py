from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');recovery=[]
for k,r in enumerate(rows):
    x,_=source(k)
    pr=np.load(here/f'prefix{k}.npy')
    for tag,b in [('a',pr[:,:4]),('p',pr[:,4:])]:
        assert np.array_equal(np.load(here.parent/f'783/{tag}{k}.npy')[:8960,3],b)
    raw=np.load(here/f'raw{k}.npy');maps=np.load(here/f'maps{k}.npy')
    assert (np.sort(maps,2)==np.arange(16)).all()
    w,C,q=config(k)
    assert np.array_equal(maps[0,0],maps[1,4]) and np.array_equal(maps[0,5],maps[1,5])
    recovery.append((maps==w).mean(2))
    past=[];future=[]
    for j in range(2):
        A=pr[j*4480:(j+1)*4480,:4].astype(int)
        z=x[(j+2)*4480:(j+3)*4480][:,w]
        old=moments(A,x[j*4480+np.arange(4480)[:,None],A])
        new=moments(C,z[np.arange(2048)[:,None],C])
        past.append(old);future.append(new)
        assert np.array_equal(maps[1-j,:2],match(old,new))
        assert np.array_equal(maps[j,3],w)
        a=raw[j,:,:,:4].astype(int);p=raw[j,:,:,4:]
        assert (a[:,:,:,None]==q[j,:,None,None,8:]).any(-1).all() and (np.diff(np.sort(a,2),axis=2)>0).all()
        y=z[2048+np.arange(1024)[:,None],q[j,:,:4]]
        e=((p-y[:,None])**2).mean(2)
        assert np.allclose(e.mean(0),s[k,j])
        for ex,i in zip(r['data'][j],[0,e[:,0].argmax()]):
            assert ex['t']==i and np.array_equal(ex['pred'],p[i]) and np.array_equal(ex['true'],y[i])
            assert np.array_equal(ex['values'],z[2048+i,a[i]]) and np.array_equal(ex['mapping'],maps[j])
    order=np.roll(np.arange(16),3)
    alt=[(n[order],D[order][:,order]) for n,D in future]
    for f,O in [(future,np.arange(16)),(alt,order)]:
        est=joint(past,f,[match(o,n)[0] for o,n in zip(past,f)])
        assert np.array_equal(est,maps[0,5,O])
    assert np.array_equal(raw[:,:,3],raw[:,:,5])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([790,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(np.mean(recovery,0));print(v.mean(0));print(a[:,1:,1:3])
for i in range(2):
    print([np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2]])
    for j,h in [(2,3),(4,5)]:print(j,h,np.quantile((v[:,i,j]-v[:,i,h])[idx].mean(1),[.025,.975]))
