from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
ids=[]
for k,r in enumerate(rows):
    x,num=source(k);ids.extend(num);fixed,opt,q=config(k)
    raw=np.load(here/f'raw{k}.npy');W=warm(k)
    old=np.load(here.parent/f'791/raw{k}.npy')
    assert np.array_equal(raw[[0,2,3,4],:,1,:12],old.reshape(4,14,15,6,12)[:,1::2,:,1].reshape(4,105,12))
    assert np.array_equal(opt[:,:,:4],np.load(here.parent/f'791/a{k}.npy')[:,1])
    for l,b in enumerate(raw):
        d=[0,1,1,0,1][l];I=np.array([i for i in range(896) if i%4==3 and 64<=i%128<124]);t=d*4480+3584+I
        A=b[:,:,:4].astype(int);Q=q[d,I]
        for h in range(7):
            g=np.arange(128*h,128*h+64)
            a=W[d,g];Y=x[4480*d+3584+g[:,None],a]
            M=np.array([Y[a==i].mean() if (a==i).any() else 0. for i in range(16)])
            L=np.array([Y[a==i][-1] if (a==i).any() else 0. for i in range(16)])
            assert np.allclose(b[15*h:15*h+15,:,12:],np.stack([M,M*0,M*0+Y.mean(),L,np.roll(M,5)]))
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
idx=np.random.default_rng([792,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,s)
print(v.mean(0).round(6));print(a[6:,1:,1:3].round(6))
for i,j in [(2,4),(3,5),(0,6),(1,7),(4,8),(5,9)]:
    x=v[:,j]-v[:,i]
    print(i,j,'change',np.quantile(x[idx].mean(1),[.025,.975],0).round(5),'raw minus change',np.quantile((x[:,1:2]-x)[idx].mean(1),[.025,.975],0).round(5))
    print('misses vs raw',np.flatnonzero(d[:,j,1]<=0))
