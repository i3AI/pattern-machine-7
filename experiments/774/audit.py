from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    for j,n in enumerate(sizes):
        def load(key):return np.load(here/f'{key}{n}_{k}.npy')
        loss=load('loss');maps=load('maps');D=load('directions')
        assert np.allclose(D[:,1:,:,0],D[:,1:,:,1])
        hist=[];mx=[];last=None
        for b,(X,Y,u,v) in enumerate(stream(k,n)):
            if last is not None:assert np.array_equal(last,X[:,0])
            last=Y[:,-1]
            if b<64:assert np.allclose(u,v)
            else:assert np.allclose((u*v).sum(1),0)
            B=maps[b,0];C=maps[b,1:]
            pred=X@B+np.roll(X,1,0)@C
            E=pred-Y
            z=np.stack([((E*u[:,None,:]).sum(-1))**2,(E*E).mean(3)])
            mx.append(z[:,0].max((1,2)))
            assert np.allclose(z.mean((2,3)),loss[b])
            if b in [40,120,180] and k==0:
                W=np.sqrt(.9**np.arange(b-1,-1,-1)).repeat(64)[:,None]
                X0,Y0,L=[np.concatenate(m)*W for m in zip(*hist)]
                assert np.allclose(B[0],np.linalg.solve(X0.T@X0+.5*np.eye(8),X0.T@Y0))
                R=Y0-X0@B[0]
                assert np.allclose(C[5,0],np.linalg.solve(L.T@L+.5*np.eye(8),L.T@R))
                assert np.allclose(np.linalg.svd(L.T@R,compute_uv=False)[0],abs(D[b,0,-1,0]@L.T@R@D[b,0,0,1]))
                for m in range(4):
                    a=D[b,m,-1,0];c=D[b,m,0,1];h=L@a
                    assert np.allclose(C[m,0],np.outer(a,c)*(h@R@c)/(h@h+.5))
            hist.append((X[0],Y[0],X[-1]))
            for pair in r['data'][j*6:(j+1)*6]:
                for o in pair:
                    if o['b']==b:
                        i,t=o['i'],o['t']
                        assert np.allclose(o['x'],X[i,t]) and np.allclose(o['left'],X[i-1,t]) and np.allclose(o['true'],Y[i,t]) and np.allclose(o['pred'],pred[:,i,t])
        for i in range(6):
            b=i//2*64+32;h=i%2
            assert np.allclose(s[k,j*6+i],loss[b:b+32,h].mean(0))
            o=r['data'][j*6+i][1];e=np.array(o['pred'][0])-o['true']
            assert np.isclose((e@o['axis'])**2 if not h else (e**2).mean(),np.max(np.array(mx)[b:b+32,h]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([774,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5))
for i in (2,8):
    for j in range(1,6):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
print('bounds',a[[0,6],1,1],a[[4,10],4,1])
