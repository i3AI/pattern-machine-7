from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,o,m,ix,y,z,past=setup(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    alt=np.where(m,x,20)
    a,b=project(alt,m,ix)
    assert np.allclose(b,d['basis']) and (np.linalg.matrix_rank(b)==4).all()
    assert np.allclose(questions(alt,m,ix[:,None]+np.arange(32))[0],y)
    assert np.allclose(questions(alt,m,ix[:,None]+np.arange(-64,0))[0],past)
    for j in range(6):
        n=64 if j<3 else 112
        train,test=split(ix,o,j%3,n)
        assert len(test)==126 and ix[train[-1]]+32<=ix[test[0]]-64 and np.array_equal(z[train].sum(0),r['counts'][j])
        for l,c in enumerate([a@p for p in b]+[a,np.zeros((len(a),1)),past]):
            q=standard(c,train)
            w=d['w'][j,l,:c.shape[1]+1]
            assert np.allclose(q[test]@w[:-1]+w[-1],d['pred'][j,:,l])
            if l<4:
                for col in [0,21]:
                    ids=train[z[train,col]];u=q[ids];v=y[ids,col]
                    coef=np.linalg.lstsq(np.vstack([u-u.mean(0),np.eye(4)*np.sqrt(len(v)*.1)]),np.r_[v-v.mean(),np.zeros(4)],rcond=None)[0]
                    assert np.allclose(coef,w[:-1,col])
        s=x[ix[test,None]+np.arange(32)]
        for t,target in enumerate([np.mean((s[:,2:]-s[:,:-2])**2,1),np.mean(np.minimum.reduce([s[:,:-2],s[:,1:-1],s[:,2:]])>.5,1)]):
            pred=d['pred'][j,:,:,12*t:12*t+12]
            e=((pred-target[:,None])**2).mean(2)
            assert np.allclose(e.mean(0),r['cost'][2*j+t])
            for case,h in zip(r['data'][2*j+t],[0,e[:,0].argmax()]):
                assert np.allclose(case['truth'],target[h]) and np.allclose(case['pred'],pred[h])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([879,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(12):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),np.where(d[:,i,5]<=0)[0])
counts=np.array([r['counts'] for r in rows])[:,:,12:]
print('min labels',counts.min((0,2)),'missing', (np.repeat([64,112],3)[None,:,None]-counts).sum((0,2)))
