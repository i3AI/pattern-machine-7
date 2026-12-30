from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for off,count in [(0,8),(12,32)]:
        train,z,wt,g,mask,s,b=world(k,count)
        d=dict(np.load(here/f'raw{k}_{count}.npz'))
        assert mask.sum()==4 and np.array_equal(np.bincount(g),[2,12,2])
        assert np.all(s[g==1].sum(1)==0)
        assert np.allclose(wt.sum(1),1)
        if k==0:
            alt=z.copy();alt[:,22:]=5
            a=test(train,alt[:,:23],wt[:,::-1])
            assert np.allclose(a['pred'][:,:,:7],d['pred'][:,:23,:7])
        for j in [0,4*count-1]:
            x=np.vstack([np.full((1,12),.5),train[:-1]])[128*j:128*j+128]
            y=train[j*128:j*128+128]
            c=x-x.mean(0);f=y-y.mean(0)
            w=np.linalg.lstsq(np.vstack([c,np.eye(12)*np.sqrt(1.28)]),np.vstack([f,np.zeros((12,12))]),rcond=None)[0]
            v=np.linalg.svd(c@w,False)[2][:4]
            assert np.allclose(w@v.T@v,d['weights'][j,:12])
        for i in range(16):
            for t in [0,16,47]:
                a=np.vstack([train[-17:],z[i,:t]])[-17:]
                f=np.clip(np.c_[a,np.ones(17)]@d['weights'],0,1)
                e=((f[:,:16]-a[1:])**2).sum(1)
                ix=d['which'][i,t]
                assert np.array_equal(e.argmin(0),ix[:12]) and e.sum(1).argmin()==ix[12]
                assert np.allclose(f[ix[:12],-1,np.arange(12)],d['pred'][i,t,0])
                assert np.allclose((f[:,-1]*wt[i]).sum(0),d['pred'][i,t,7])
        for j in range(12):
            group=[1,0,2][j//4];lo,hi=(16,48) if j%4<2 else (0,16)
            err=(d['pred'][g==group,lo:hi]-z[g==group,lo:hi,None])**2
            e=(err if j%2 else err[:,:,:,mask]).mean(-1)
            assert np.allclose(r['cost'][off+j],e.mean((0,1)))
            for a in r['data'][off+j]:
                i=a['i'];t=a['t']
                assert np.allclose(a['truth'],z[i,t]) and np.allclose(a['pred'],d['pred'][i,t]) and np.allclose(a['x'],z[i,t-1] if t else train[-1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([866,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in [0,1,2,4,5,8,12,13,14,16,17,20]:
 print(i,v[:,i].mean(0).round(5),a[i,:,1].round(5),np.where(d[:,i,1]<=0)[0])
print('mixed failed vs Recent', [np.where(d[:,i,6]<=0)[0] for i in [0,12]])
