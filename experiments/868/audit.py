from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    for off,count in [(0,32),(8,96)]:
        train,z,p,s,laws=world(k,count);b=p[4:8]
        d=dict(np.load(here/f'raw{k}_{count}.npz'))
        assert np.all(s[:12].sum(1)==0) and np.all(np.prod(s,1)==1) and np.all(np.prod(laws,1)==-1)
        assert set(np.count_nonzero(np.diff(laws,axis=0),1))<={0,2,4}
        assert np.allclose(d['basis'][[0,1,2,4]]@d['basis'][[0,1,2,4]].transpose(0,2,1),np.eye(12))
        assert np.allclose(d['basis'][3,:4],cluster(d['weights']))
        delta=np.diff(d['weights'][:,:12],axis=0)
        g=delta.transpose(0,2,1)@delta
        def diag(q):return np.sum(np.diagonal(q@g@q.T,axis1=1,axis2=2)**2)
        assert diag(d['basis'][0])>=diag(np.eye(12))
        h=train[:256];a=np.vstack([np.full((1,12),.5),h[:-1]])
        w=np.linalg.lstsq(np.vstack([a-a.mean(0),1.6*np.eye(12)]),np.vstack([h-h.mean(0),np.zeros((12,12))]),rcond=None)[0]
        assert np.allclose(w,d['weights'][0,:12])
        assert np.allclose(r['align'][off//8],np.abs(d['basis']@b.T).max(1).mean(1))
        if k==0:
            alt=z.copy();alt[:,25:]=35
            q=runnet(train,alt[:,:26],np.eye(12))
            assert np.allclose(q['pred'][:,:,:3],d['pred'][:,:26,:3])
            assert np.allclose(q['pred'][:,:,5:],d['pred'][:,:26,5:])
        for i in range(len(z)):
            for t in [0,16,24,47]:
                h=np.vstack([train[-17:],z[i,:t]])[-17:]
                f=np.c_[h,np.ones(17)]@d['weights']
                e=f[:,:16]-h[1:]
                w=(e**2).sum((1,2)).argmin()
                assert w==d['whole'][i,t]
                for j,p in enumerate(d['basis']):
                    l=((e@p.T)**2).sum(1).argmin(0)
                    assert np.array_equal(l,d['choices'][i,t,j])
                    v=f[w,-1]@(np.eye(12)-p.T@p)+np.diag(f[l,-1]@p.T)@p
                    assert np.allclose(v,d['pred'][i,t,j])
        for j in range(8):
            g=slice(0,12) if j<4 else slice(12,16)
            h=slice(0,16) if j%4>1 else slice(16,48)
            e=d['pred'][g,h]-z[g,h,None]
            if not j%2:e=e@b.T
            assert np.allclose((e**2).mean((0,1,3)),r['cost'][off+j])
            for a in r['data'][off+j]:
                i=a['i'];t=a['t']
                assert np.allclose(a['truth'],z[i,t]) and np.allclose(a['pred'],d['pred'][i,t]) and np.allclose(a['x'],z[i,t-1] if t else train[-1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([868,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print(np.mean([r['align'] for r in rows],0))
for i in [0,1,2,4,8,9,10,12]:
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),np.where(d[:,i,6]<=0)[0])
print([[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,7)] for i in [0,8]])
