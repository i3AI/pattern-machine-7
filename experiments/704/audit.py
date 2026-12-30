from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
a=np.array(json.loads((here/'estimates.json').read_text()))
assert s.shape==(12,4,64,10)
assert np.allclose(s[:,:,:,0],s[:,:,:,7])
for k,row in enumerate(rows):
    assert np.allclose(row['cost'],s[k].mean(1))
    for l,L in enumerate((2,6)):
        r=np.random.default_rng([704,k,L])
        z=lambda n:r.normal(size=(n,16))
        signs=lambda n:r.choice([-1.,1.],(n,4))
        world=[];maps=[]
        for i in range(L):
            u,v=[np.linalg.qr(z(16))[0] for _ in range(2)]
            wire=r.integers(0,4,16)
            world.append((u,v,wire))
            X=[];Y=[]
            for _ in range(32):
                x,c=z(64),signs(64)
                X.append(np.hstack([x*m[:,None] for m in c.T]))
                Y.append(.95*((x@u)*c[:,wire])@v+np.sqrt(1-.95**2)*z(64))
            X=np.vstack(X)
            maps.append(np.linalg.solve(X.T@X+np.eye(64),X.T@np.vstack(Y)).reshape(4,16,16))
        for n in (2048,4096):
            x=y=z(n)
            cs=[signs(n) for _ in range(L)]
            for (u,v,wire),c in zip(world,cs):y=.95*((y@u)*c[:,wire])@v+np.sqrt(1-.95**2)*z(n)
        g=z(8192).reshape(4096,2,16)
        g/=np.linalg.norm(g,axis=2,keepdims=True)
        target=np.einsum('bgi,bi->bg',g,y)
        w=g
        for m,c in reversed(list(zip(maps,cs))):
            w=np.einsum('bgi,bh,hji->bgj',w,c,m,optimize=True)
        j=abs(w).argmax(2)
        assert np.isclose(row['switch'][l],(j[:,0]!=j[:,1]).mean())
        for method,sel in [(0,j),(3,j[:,::-1])]:
            b,h=np.indices(sel.shape)
            p=w[b,h,sel]*x[b,sel]
            xx=x.copy()
            xx[b[:,0],sel[:,0]]*=-1
            assert np.allclose(answer(w,sel,xx)[:,0],-p[:,0])
            for q,t in enumerate([abs(target)-np.where(p>=0,1,-1)*target,(p-target)**2]):
                assert np.allclose(t.reshape(64,-1).mean(1),s[k,l*2+q,:,method])
        for ex in row['data'][l]:
            t=ex['t']
            assert np.allclose(ex['g'],g[t]) and np.allclose(ex['y'],y[t]) and np.allclose(ex['w'],w[t])
            assert np.allclose(ex['target'],target[t])
            for h in range(2):
                for m,i in enumerate(ex['ix'][h]):
                    v=np.array(ex[{6:'known',8:'direct'}.get(m,'w')])[h]
                    expected=v@x[t] if m==9 else 0 if m==5 else v[i]*x[t,i]
                    assert np.isclose(expected,ex['p'][h][m])
                    if m not in (5,9):assert 0<=i<16
d=np.array([row['cost'] for row in rows])
assert np.allclose(d,s.mean(2))
print(d.mean(0).round(5))
d-=d[:,:,:1].copy()
idx=np.random.default_rng([704,1]).integers(0,12,(50000,12))
for i in range(4):
    assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],axis=0).T)
    assert np.array_equal(a[i,:,3],(d[:,i]>0).sum(0))
    print(i,'lower',a[i,:,1].round(5),'lost',[(m,np.flatnonzero(d[:,i,m]<=0).tolist()) for m in [1,2,3,4,5,8]])
f=np.array([r['switch'] for r in rows])
print('switch mean and min',f.mean(0),f.min(0))
