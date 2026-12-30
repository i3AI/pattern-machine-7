from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    X,Y,s,x,y,t,q,T=series(k)
    P,I,R,L=[np.load(here/f'{name}{k}.npy') for name in ['out','ids','routes','loss']]
    assert len(P)==9064 and (s!=t).all() and np.isfinite(P).all()
    assert np.array_equal(L[1:].argmin(2),R[2:])
    assert np.array_equal(P[:,0],P[np.arange(len(t)),4+R[np.arange(len(t))//128,t]])
    for j in range(2,len(I)):
        z=I[j]
        assert (z<j-1).all() and (z[z>=0]>=max(0,j-64)).all()
        assert np.array_equal(z[8,:min(16,j-1)],np.arange(max(0,j-17),j-1))
        assert (z[4:8]==z[4]).all() and (z[8:12]==z[8]).all() and (z[12:]==z[12]).all()
        if j in (8,28,44,56,63,70):
            K=np.arange(max(0,j-64),j-1)
            costs=[]
            for h in range(4):
                test=np.arange(128*j-64,128*j);test=test[s[test]==h]
                c=[]
                for i in K:
                    a=np.arange(i*128,i*128+128);a=a[s[a]==h]
                    U=x[a].reshape(-1,4);V=y[a].reshape(-1,4)
                    w=np.linalg.solve(U.T@U+.01*len(U)*np.eye(4),U.T@V)
                    c.append(np.mean((x[test]@w-y[test])**2))
                costs.append(c)
            for h,c in enumerate(costs+[np.mean(costs,axis=0)]):
                a=z[h,z[h]>=0]
                assert np.isclose(np.sum(np.sort(c)[:len(a)]),np.sum(np.asarray(c)[a-K[0]]))
    reg=T[:,:,0].max(1)[:,None]-np.take_along_axis(T[:,:,0],P[:,:,:,0].argmax(2),1)
    err=np.square(P-T[:,None]).mean((2,3))
    for j,m in enumerate(masks(len(t))):
        z=np.flatnonzero(m)
        for i,H in enumerate([reg,err]):
            assert np.allclose(r['cost'][j*2+i],H[m].mean(0))
            for ex,l in zip(r['data'][j*2+i],[z[0],z[H[z,0].argmax()]]):
                assert ex['i']==l and np.array_equal(ex['truth'],T[l]) and np.array_equal(ex['pred'],P[l])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([819,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(8,14):print(i,a[i,1:,1:3].round(4),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,3)])
print('return change',np.quantile((v[:,10:14,0]-v[:,:4,0])[idx].mean(1),[.025,.975],0))
