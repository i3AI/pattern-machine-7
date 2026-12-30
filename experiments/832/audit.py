from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    y,perm,info=stream(k);x=y[3072:]
    one,four,P,W,S=[D[h] for h in ['one','four','P','W','score']]
    assert np.isfinite(P).all() and len(y)==9216
    assert np.allclose(P[:,:5],W@four)
    def roll(e,h):
        v=np.lib.stride_tricks.sliding_window_view(e,16,axis=0).mean(-1)
        return v[:len(x)-h-15]
    for h,p,j in [(1,one,2),(4,four,1)]:
        err=np.square(p[:-h]-x[h:,None]).mean(2)
        assert np.allclose(S[15+h:,j],roll(err,h))
    assert np.allclose(D['target'][:-4],err-err.mean(1,keepdims=True))
    assert np.allclose(D['short'],S[:,2])
    assert np.allclose(W[:,:,0:1]*np.exp((S[:,:,0:1]-S)/.01),W)
    if k==0:
        q=y.copy();q[5789:]=1-q[5789:]
        mixed=bank(q,perm)
        for key in ['P','W','score','one','four']:assert np.allclose(mixed[key][:2717],D[key][:2717])
        for start in [64,1536,3136,6016]:
            for key,j in [('short',0),('raw',3)]:
                z=D[key][max(0,start-2052):start-4]
                b=D['target'][max(0,start-2052):start-4]
                mu=z.mean(0);sd=np.maximum(z.std(0),.0001)
                f=(z-mu)/sd
                w=np.linalg.lstsq(np.vstack([f,np.sqrt(.01*len(z))*np.eye(f.shape[1])]),np.vstack([b-b.mean(0),np.zeros((f.shape[1],16))]),rcond=None)[0]
                assert np.allclose(S[start:start+64,j],(D[key][start:start+64]-mu)/sd@w+b.mean(0))
    c,src,rev,age,n=info[3072:].T
    loss=((P[:-4]-x[4:,None])**2).mean(2)
    for j in range(6):
        idx=np.flatnonzero((c>=2)&(src==j//3)&(age<n-4)&[age>=0,age<64,rev==1][j%3])
        assert len(idx)>0 and np.allclose(loss[idx].mean(0),r['cost'][j])
        for e,i in zip(r['data'][j],[idx[0],idx[loss[idx,0].argmax()]]):
            assert e['i']==i+3072 and np.array_equal(e['pred'],P[i]) and np.array_equal(e['truth'],x[i+4])
            assert np.array_equal(e['four'],four[i]) and np.array_equal(e['W'],W[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([832,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for h in [0,1,3,4]:
    print(h,a[h,1:,1:3].round(5),[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,6)])
