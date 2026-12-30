from run import *
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    m=scores[k].mean((2,3))
    assert np.allclose(np.concatenate([m.mean(1,keepdims=True),m],1).reshape(-1,8),row['cost'])
    assert np.allclose(scores[k,0,...,5:7],scores[k,1,...,5:7])
    stream=data(k).reshape(3,32,1024)
    for i in range(3):
        net=Net(k,i);past=[]
        for t,b in enumerate(stream[i]):
            w=windows(b)
            raw=b.reshape(32,32)
            assert np.allclose(w[:,-1],(np.diff(raw[3:],axis=1)==0).mean(1))
            for j,off in enumerate([0,1,3]):
                z=raw[off:off+29].reshape(-1,8)
                target=np.array([np.bincount(a,minlength=16) for a in z]).reshape(29,64)/8
                assert np.array_equal(w[:,64*j:64*j+64],target)
            if t>=16:
                assert net.n==29*t
                for l,width in enumerate([2,8]):
                    p,codes=net.predict(w[:,:64],width)
                    e=(p-w[:,None,64:])**2
                    assert np.allclose(scores[k,l,i,t-16],np.stack([e[:,:,:64].sum(2),e[:,:,64:128].sum(2),e[:,:,128]],1))
                    for ex in row['data'][3*l+i]:
                        if ex['t']!=t-16:continue
                        n=ex['j']
                        assert np.allclose(ex['p'],p[n]) and np.allclose(ex['y'],w[n,64:]) and np.allclose(ex['x'],w[n,:64])
                        for u,v in zip(ex['code'],codes):assert np.allclose(u,v[n])
                    if t in (16,31):
                        r=np.concatenate(past);avg=r.mean(0);r-=avg
                        a,c=net.state()
                        assert np.allclose(a,avg) and np.allclose(c,r.T@r)
                        B=net.bases(c,width)
                        def projection(x,y):
                            f=np.linalg.solve(x.T@x+.01*np.eye(64),x.T@y)
                            v=np.linalg.svd(x@f,full_matrices=False)[2][:width].T
                            return np.linalg.qr(f@v)[0]
                        x,y,z=np.split(r[:,:192],3,axis=1)
                        u=projection(x,y@projection(y,z))
                        assert np.allclose(u@u.T,B[0]@B[0].T,atol=1e-6)
                        for j,h in enumerate(B):
                            assert np.allclose(h.T@h,np.eye(h.shape[1]))
                            v=x@h
                            f=np.linalg.solve(v.T@v+.01*np.eye(v.shape[1]),v.T@r[:,64:])
                            assert np.allclose(codes[j]@f+avg[64:],p[:,j])
            net.learn(w);past.append(w)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([723,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
for i in [1,13]:
    print(v.mean(0)[i-1:i+2].round(6))
    print(a[i,:,1:3].round(6),d.mean(0)[i+3:i+10:3,1])
    print('failed',[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,3,4,7]])
