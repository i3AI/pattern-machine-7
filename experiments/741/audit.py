from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    x=stream(k)
    bits=np.packbits((x[:-1].reshape(34,2,1024,8)[:,0]>0).astype('uint8')).tobytes()
    assert bits==(here.parent/'434/code.txt').read_bytes()[38080*k:38080*k+34816]
    mask=np.random.default_rng([741,k]).random((68,256,4)).argsort(2)<2
    pred=np.load(here/f'pred{k}.npy')
    assert np.allclose(r['cost'],s[k].mean(1))
    for i,p in enumerate(pred):
        t=52+i;n=t*256;m=mask[t];z=i%2*3;sl=slice(i//2*256,i//2*256+256)
        for j,(target,est) in enumerate([(x[n:n+256],p[:,:,:32]),(x[n+1:n+257],p[:,:,32:64]),(x[n+1:n+257,:8],p[:,:,64:])]):
            e=((est-target[:,None])**2).transpose(0,2,1)
            if not j:e=e[np.repeat(~m,8,1)].reshape(256,16,7)
            assert np.allclose(e.mean(1),s[k,z+j,sl])
        if i<2 and k in (0,11):
            q=x[n-2048:n+256].copy()
            q[2048+31,np.repeat(~m[31],8)]=999
            q[2048+32:]=-50
            test,ctx=forecast(q[:2048],q,m)
            assert np.allclose(test[:31],p[:31]) and np.allclose(test[31,:,:64],p[31,:,:64])
            assert np.array_equal(ctx[3][31],x[n+27:n+31].flatten())
            assert np.allclose(ctx[0][23],ctx[4][31])
            # Local conditional check via direct regression on visible readings
            obs=np.flatnonzero(np.repeat(m[31],8))
            tr=x[n-2044:n-1,obs];out=np.column_stack([x[n-2044:n-1],x[n-2043:n]])
            u=tr-tr.mean(0)
            b=np.linalg.solve(u.T@u+np.eye(16),u.T@(out-out.mean(0)))
            assert np.allclose(out.mean(0)+(x[n+31,obs]-tr.mean(0))@b,p[31,1,:64])
    for d,pair in enumerate(r['data']):
        for o in pair:
            t=o['t'];j=o['j'];n=t*256+j
            assert t%2==d and np.array_equal(mask[t,j],o['mask'])
            assert np.allclose(o['p'],pred[t-52,j]) and np.allclose(o['y'][:64],x[n:n+2].flatten())
            assert np.allclose(o['past'],x[n-12:n])
        assert s[k,d*3,:,0].argmax()==(pair[1]['t']-52)//2*256+pair[1]['j']
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([741,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0).round(6))
for i in range(6):
 print(i,'lower',a[i,:,1].round(6),'wins',a[i,:,3].astype(int),'upper excess pct',(-100*a[i,:,1]/v[:,i].mean(0)).round(2))
 for j in range(1,7):
    if 0<a[i,j,3]<12:print(j,np.flatnonzero(d[:,i,j]<=0))

