from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    X,Y,train,g,rules=stream(k,4)
    u=Unit(4,np.random.default_rng([806,k,4,1]))
    for m in [1,2]:
        for x,y in train(m):u.observe(x,y)
    b=Bridge(u,np.random.default_rng([807,k,1]))
    pred,msg,end,flags=[np.load(here/f'{f}{k}.npy') for f in ['pred','messages','exit','flags']]
    old=np.load(here.parent/f'806/out{k}_4.npy')[1,:,0]
    assert np.allclose(r['keep'],((np.stack([old,end])-Y[:,0,1])**2).mean((1,2,3,4)))
    cases=list(extra(k,g,rules))
    x,y,sw=map(np.stack,zip(*cases))
    assert np.array_equal(flags,sw[-1024:])
    z=np.einsum('tcnfi,tcnfj->tcnij',x[:,:,0],y[:,:,0]).reshape(3072,2,4,16)/4
    code=((z-b.mean)*b.basis).sum(3)/b.std
    assert np.allclose(code[-1024:,0],msg[:,0])
    ix=np.arange(2048,3072)[:,None]-np.arange(4,0,-1)
    A,B=code[ix].transpose(2,0,1,3)
    recent=np.linalg.solve(A.transpose(0,2,1)@A+.2*np.eye(4),A.transpose(0,2,1)@B)
    assert np.allclose(msg[:,6],(msg[:,:1]@recent)[:,0])
    maps=b.mean[1]+(msg[:,1:]*b.std[1])[:,:,:,None]*b.basis[1]
    assert np.allclose(pred[:,:6],x[-1024:,None,1,1]@maps.reshape(1024,6,4,4,4))
    loss=np.square(pred-y[-1024:,None,1,1]).mean((2,3,4))
    for i,mask in enumerate([np.ones_like(flags),flags,~flags]):
        assert np.allclose(r['cost'][i],loss[mask].mean(0))
        w=np.flatnonzero(mask)
        for ex,j in zip(r['data'][i],[w[0],w[loss[w,0].argmax()]]):
            assert ex['i']==j and np.array_equal(ex['pred'],pred[j,:,ex['j']])
            assert np.allclose(ex['history'],code[np.stack([ix[j],ix[j]-32])])
            assert np.array_equal(ex['truth'],y[2048+j,1,1,ex['j']])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([807,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
print(a[0,:,1:3])
for i in range(3):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,7)])
keep=np.stack([r['keep'] for r in rows])
print('keep',keep.mean(0),np.quantile(np.diff(keep,axis=1)[idx].mean(1),[.025,.975]),np.diff(keep,axis=1).ravel())
print('changes',sum(np.load(here/f'flags{k}.npy').sum() for k in range(12)))
