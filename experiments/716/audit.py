from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
assert s.shape==(12,24,512,7)
for k,row in enumerate(rows):
    r,a,b,m,laws,test=world(k)
    assert np.array_equal(a[1],b[1]) and np.sum(a[0]!=b[0])==18
    assert np.all(np.bincount(b[0])==6)
    noise=[]
    net=Net()
    for _ in range(128):
        data=batch(r,a,m,laws)
        for c,x,y,*extra in data:
            assert not m[x[:,:-1],x[:,1:]].any()
            h=a[c[:,None],x]
            if h.shape[1]>1:h=laws[0].ravel()[6*h[:,::2]+h[:,1::2]]
            if extra:
                assert np.array_equal(h,extra[0])
                h=laws[1].ravel()[h[:,0]*6+h[:,1]][:,None]
            noise.extend(h[:,0]!=y)
        net.train(data)
    assert .09<np.mean(noise)<.11
    old=[u.c.copy() for u in (net.mid,net.high,net.flat,net.given)]
    before=norm(net.low)
    for _ in range(32):
        c,x,y=batch(r,b,m,laws,True)[0]
        net.singles(c,x[:,0],y)
    for v0,u in zip(old,(net.mid,net.high,net.flat,net.given)):assert np.array_equal(v0,u.c)
    for i,(x,g) in enumerate(test):
        assert m[x[:,:-1],x[:,1:]].all() and np.allclose(np.linalg.norm(g,axis=1),1)
        y,z=effects(b,np.full(len(x),i),x,laws)
        p,_,_=net.issue(i,x,z,before)
        assert np.allclose(p.sum(-1),1) and np.allclose(p[:,3],1/6)
        picks=np.einsum('bgme,be->bgm',p.reshape(512,8,7,6),g).argmax(1)
        vals=g[np.arange(512)[:,None],y.reshape(512,8)]
        # Uniform category probabilities tie by design.
        picks[:,3]=0
        assert np.allclose(s[k,8+2*i],vals.max(1)[:,None]-vals[np.arange(512)[:,None],picks])
        err=((p-(.88*E[y]+.02)[:,None])**2).sum(-1)
        assert np.allclose(s[k,9+2*i],err.reshape(512,8,7).mean(1))
        for j in range(i,12,2):
            for ex in row['data'][j]:
                q=ex['j'];idx=slice(q*8,q*8+8)
                assert np.array_equal(ex['x'],x[idx]) and np.allclose(ex['g'],g[q])
                h=(a if j%6<2 else b)[i,x[idx]]
                t=laws if j<6 else [np.add.outer(np.arange(6),np.arange(6))%6]*2
                pair=t[0][h[:,::2],h[:,1::2]]
                assert np.array_equal(ex['z'],pair) and np.array_equal(ex['y'],t[1][pair[:,0],pair[:,1]])
                assert np.allclose(ex['regret'],s[k,2*j,q])
                assert np.allclose(np.array(ex['p']).sum(2),1)
    assert np.allclose(row['cost'],s[k].mean(1))
    assert np.allclose(s[k,0,:,0],s[k,0,:,5])
    assert np.allclose(s[k,2:4,:,5:],s[k,10:12,:,5:])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([716,2]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print('regret',v.mean(0)[::2].round(5))
print('lower',a[[8,10,20,22],:,1].round(5))
print('stable upper',np.quantile((v[:,10,0]-v[:,2,0])[idx].mean(1),.975))
print('lost',[(j,np.flatnonzero(d[:,8,j]<=0).tolist()) for j in range(1,7)])
print('revised',[r['metrics'][4]['revised'] for r in rows])
print('mse',v.mean(0)[[9,11,21]].round(5))
print('means by phase',np.mean([[[u['single'],u['pair']] for u in r['metrics'][:6]] for r in rows],0))
