from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,order=sample872(k);d=dict(np.load(here/f'raw{k}.npz'))
    if k==0:
        alt=x.copy();alt[800:]=.8
        q=stream(alt)
        assert np.allclose(q['pred'][:32],d['pred'][:32]) and np.allclose(q['pred'][32,:,0],d['pred'][32,:,0])
    for t in [768,769,1024,1536,2150,2303]:
        i=t-768
        for mode,n in enumerate([24,48]):
            end=(t-1)//32;start=max(0,end-n)
            h=d['c'][t-9:t]
            e=np.c_[h[:-1],np.ones(8)]@d['bank'][start:end]-h[1:]
            ids=(e**2).mean(1).argmin(0)+start
            assert np.array_equal(ids,d['choice'][i,mode]) and (ids.max()+1)*32<t
            assert np.allclose((np.r_[h[-1],1]@d['bank'])[ids,np.arange(12)],d['codes'][i,2*mode])
        for j,n in enumerate([1,32,768]):
            a=x[t-n:t,:-1].reshape(-1,12);u=x[t-n:t,1:].reshape(-1,12)
            v=a-a.mean(0);p=np.linalg.solve(v.T@v+len(a)*.01*np.eye(12),v.T@(u-u.mean(0)))
            assert np.allclose(p,d['direct'][i,j,:12]) and np.allclose(u.mean(0)-a.mean(0)@p,d['direct'][i,j,-1])
        avg=x[t-1].mean(0)
        a=np.vstack([x[t-1,-1],x[t,:-1]])
        p=(a-avg)@(d['codes'][i]@d['b']+d['mu'].ravel()).reshape(5,12,12)+avg
        assert np.allclose(np.clip(p,0,1),d['pred'][i,:5])
    for j in range(12):
        mode=j//6;ids=[2*mode,2*mode+1,4,5,6,7,8]
        start=np.where(order==j%6//2)[0][0]*256
        for z in [0,1]:
            h=np.arange(start,start+(256 if j%2 else 16))+z*768
            e=((d['pred'][h][:,ids]-x[h+768,None])**2).mean((0,2,3))
            assert np.allclose(e,r['separate'][j][z])
        for a in r['data'][j]:
            t=a['i']
            assert np.allclose(a['truth'],x[t,0]) and np.allclose(a['pred'],d['pred'][t-768,ids,0]) and np.allclose(a['x'],x[t-1,-1])
    assert np.allclose(r['cost'],np.mean(r['separate'],1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([872,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(12):print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),np.where(d[:,i,4]<=0)[0])
print(np.mean([r['separate'] for r in rows],0)[:,:,0])
for j in [0,1,2]:
 print('min lower vs sensory',np.array([np.quantile((v[:,i,3:6]-v[:,i,j,None])[idx].mean(1),.025,0).min() for i in range(1,12,2)]))
