from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    I=digits(k)[:,1:13,1:13];X=flatten(digits(k))
    perm,R,ids=tasks(k)
    for h,w in enumerate([3,6]):
        P=square(np.load(here/f'p{k}_{h}.npy'))
        T=[]
        for i,j in enumerate(ids[h]):
            g=j if h else j//4
            y=6*(g//2)+(0 if h else 3*(j%4//2));x=6*(g%2)+(0 if h else 3*(j%2))
            T.append(I[i+2048,y:y+w,x:x+w])
        T=np.stack(T)
        for start in range(0,1024,256):
            n=2048+start
            f=Field();f.mean=X[:n].mean(0);f.C=np.cov(X[:n].T,bias=True)
            M=f.models(perm,R)
            for j in range(4 if h else 16):
                W,idx=f.query(M,j,h)
                assert not W[:,idx].any()
                z=start+np.flatnonzero(ids[h][start:start+256]==j)
                masked=X[2048+z].copy();masked[:,idx]=100
                pred=square(f.mean[idx]+np.einsum('ni,mij->nmj',masked-f.mean,W))
                assert np.allclose(pred,P[z])
        loss=np.square(P-T[:,None]).mean((2,3))
        reg=T.mean(2).max(1)[:,None]-T.mean(2)[np.arange(len(T))[:,None],P.mean(3).argmax(2)]
        for l,H in enumerate([loss,reg]):
            idx=2*h+l
            assert np.allclose(H.mean(0),r['cost'][idx])
            for ex,j in zip(r['data'][idx],[0,H[:,0].argmax()]):
                assert ex['i']==j+2048 and np.array_equal(ex['pred'],P[j]) and np.array_equal(ex['truth'],T[j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([814,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[:,:,1:3].round(6))
for i in range(4):print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
