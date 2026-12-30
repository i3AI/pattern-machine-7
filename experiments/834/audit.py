from run import *
from collections import Counter
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    y=stream(k);raw=np.load(here/f'raw{k}.npy')
    assert raw.shape==(12288,14) and np.isfinite(raw).all()
    assert (raw[:,6:]>=0).all() and (raw[:,6:]<32).all()
    assert np.array_equal(raw[:,9],raw[:,11])
    seq=y.tobytes()
    for i in range(4096,len(y),1024):
        b=max(4,i-4096);z=raw[i-4096:i-3072]
        train=range(b,i)
        contexts=set(seq[t-4:t] for t in train)
        assert np.array_equal(z[:,0],[seq[t-4:t] not in contexts for t in range(i,i+1024)])
        counts=Counter(seq[b:i])
        p=(np.array([counts[u] for u in seq[i:i+1024]])+1)/(i-b+256)
        for l in range(1,5):
            inputs=Counter(seq[t-l:t] for t in train)
            pairs=Counter(seq[t-l:t+1] for t in train)
            den=np.array([inputs[seq[t-l:t]] for t in range(i,i+1024)])
            num=np.array([pairs[seq[t-l:t+1]] for t in range(i,i+1024)])
            p=(num+8*p)/(den+8)
        assert np.allclose(p,z[:,5])
        if k==0 and i in (4096,12288):
            x=np.stack([y[b-l:i+1024-l] for l in (4,3,2,1)],1)
            x[i-b+400:]=0
            P,C,L,V=predict(x,y[b:i])
            assert np.array_equal(C[:400],z[:400,6:10])
            assert np.allclose(P[np.arange(400),:,y[i:i+400]],z[:400,1:6])
    for j in range(4):
        t=np.array([a for a in range(4096,len(y)) if a%1024>=4 and a//1024%2==j//2 and (j%2 or raw[a-4096,0])])
        loss=-np.log2(raw[t-4096,1:6])
        assert len(t)==r['counts'][j] and np.allclose(loss.mean(0),r['cost'][j])
        for e,i in zip(r['data'][j],[t[0],t[loss[:,0].argmax()]]):
            assert e['i']==i and e['truth']==y[i] and np.array_equal(e['x'],y[i-4:i])
            assert np.allclose(np.array(e['pred'])[:,y[i]],raw[i-4096,1:6])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([834,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5));print(a[[0,2]].round(5))
print(np.mean([r['counts'] for r in rows],0))
for h in [0,2]:
    print(h,[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,5)])
