from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,o,m,ix,a=setup(k);test=ix>=49152;pre=ix<24576
    assert (ix%8192>=64).all() and len(ix)==254*9
    alt=np.where(m,x,51.)
    with np.load(here.parent/f'877/raw{k}.npz') as old:
        assert np.allclose(a,summaries(alt,m,ix,old['f'][:,1],old['s'][:,1]))
    for n in [8,32]:
        y,z=labels(x,m,ix,n);h,t=labels(alt,m,ix,n)
        assert np.allclose(h,y) and np.array_equal(t,z)
        if n==8:base,u=encode(a,y,z,pre)
    assert (np.linalg.matrix_rank(base)==4).all() and np.allclose(base[3,36:],0)
    ids=ix[test];src=o[(ids//8192)%3]
    for off,n in [(0,16),(6,128)]:
        d=dict(np.load(here/f'raw{k}_{n}.npz'));train=d['train']
        assert np.allclose(d['basis'],base) and len(train)==3*n and ((ix[train]>=24576)&(ix[train]<49152)).all()
        for j,c in enumerate([u@b for b in base]+[u,u[:,:36],np.zeros((len(a),1))]):
            v=standard(c,train)
            w=d['weights'][j,:v.shape[1]+1]
            assert np.allclose(d['pred'][:,j],v[test]@w[:-1]+w[-1])
            for col in [0,23]:
                ind=train[z[train,col]]
                l=v[ind]-v[ind].mean(0);b=y[ind,col]
                coef=np.linalg.lstsq(np.vstack([l,np.eye(l.shape[1])*np.sqrt(len(ind)*.1)]),np.r_[b-b.mean(),np.zeros(l.shape[1])],rcond=None)[0]
                assert np.allclose(coef,w[:-1,col])
        for j in range(6):
            q=np.where(src==j//2)[0];sl=slice(0,12) if j%2 else slice(12,24)
            truth=np.stack([(x[i:i+32].mean(0) if j%2 else x[i:i+32].var(0)) for i in ids[q]])
            p=d['pred'][q,:,sl]
            e=((p-truth[:,None])**2).mean(2)
            assert np.allclose(r['cost'][off+j],e.mean(0))
            for case,i in zip(r['data'][off+j],[0,e[:,0].argmax()]):
                assert np.allclose(case['pred'],p[i]) and np.allclose(case['truth'],truth[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([878,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(12):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),np.where(d[:,i,1+i%2]<=0)[0])
print('raw vs simple',np.quantile((v[:,:,6]-v[:,:,3])[idx].mean(1),[.025,.975],0).round(6))
