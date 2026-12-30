from run import *
from collections import Counter
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    C,R,P,s,t=[D[h] for h in ['C','rec','prob','selected','idx']]
    y=extension(k);old=stream(k);T=old[11264:15360]
    assert np.array_equal(t,np.concatenate([np.arange(a+2,a+488) for a in range(0,8192,512)]))
    assert len(set(s))==256 and np.array_equal(np.bincount(t[s]//512),np.full(4,64))
    truth=np.array([y[i] in y[i+9:i+25] for i in t])
    assert (C[:,:4]<32).all() and (C>=0).all()
    assert np.array_equal(C[4096:,5],y[t-1].astype(int)*256+y[t])
    if k==0:
        q=np.column_stack([y[t-1],y[t]])
        z=old.copy();z[15360:]=0
        q[2048:]=121
        a,_,_=encode(z,q)
        assert np.array_equal(a[:4096+2048],C[:4096+2048])
    prior=(np.bincount(T,minlength=256)+1)/4352
    for j,a in enumerate(C.T):
        b=a[4096:]
        total=Counter(b[s]);pos=Counter(b[s[truth[s]]])
        assert np.allclose(R[:,j],[(pos[h]+4*truth[s].mean())/(total[h]+4) for h in b])
        count=Counter(a[:4096]);pairs=Counter(zip(a[:4096],T))
        assert np.allclose(P[:,j],[(pairs[h,c]+8*prior[c])/(count[h]+8) for h,c in zip(b,y[t+1])])
    for i in range(4):
        test=np.flatnonzero((t//512%2==i//2)&(t>=2048))
        assert len(test)==2916
        loss=[(R-truth[:,None])**2,-np.log2(P)][i%2]
        assert np.allclose(r['cost'][i],loss[test].mean(0))
        for e,u in zip(r['data'][i],[test[0],test[loss[test,0].argmax()]]):
            assert e['i']==t[u] and np.array_equal(R[u],e['pred']) and e['truth']==truth[u]
            assert np.allclose(np.array(e['dist'])[:,y[t[u]+1]],P[u])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([835,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[:,1:,1:3].round(6))
for h in [0,2]:
    print(h,[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,6)])
    print('vs Last',np.percentile((v[:,h,:4]-v[:,h,4:5])[idx].mean(1),[2.5,97.5],axis=0))
