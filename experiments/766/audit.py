from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,ids=source(k);state=load('state')
    assert np.array_equal(x,load('x')) and np.array_equal(ids,load('ids')) and len(set(ids))==960 and not seen.intersection(ids)
    seen.update(ids)
    assert np.array_equal(state[0],np.broadcast_to(state[0,0],state[0].shape))
    assert np.all(state[:,3,:51]==state[0,3,:51])
    i=0
    for j in (2,1,0):
        p=load(f'p{j}_');d=2**j
        assert np.array_equal(np.load(here.parent/'763'/f'p{j}_{k}.npy')[:,0],p[:,5])
        for phase,L in [(q,4480) for q in range(5)]+([(2,512),(4,512)] if j==2 else []):
            t=np.arange(phase*4480+d-1,phase*4480+L-d,d)
            e=((p[t//d]-x[t+d,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,i])
            for o in r['data'][i]:
                a=o['t'];assert a in t and np.allclose(o['x'],x[max(0,a-2*d+1):a+1]) and np.allclose(o['pred'],p[a//d]) and np.array_equal(o['true'],x[a+d])
            assert np.isclose(e[(t==a),0],e[:,0].max());i+=1
    if k==0:
        from pm7.integrated.r766.unit import forward,bias,adjoint
        for l in range(5):
            for j in range(3):
                d=2**j;p=load(f'p{j}_')
                if l==4:
                    X=bias(np.pad(x,((d,0),(0,0)))[np.arange(d-1,len(x),d)[:,None]+np.arange(d+1)].reshape(len(p),-1))
                else:
                    start=[51,115,147][j]
                    X=bias(state[:,l,start:start+64//d].reshape(-1,4))
                for b in [1,69,141,219,349]:
                    t=b*64//d;A=X[:t-1];Y=x[2*d-1:t*d:d]
                    B=np.linalg.solve(A.T@A+.5*np.eye(A.shape[1]),A.T@Y)
                    assert np.allclose((X[t:t+64//d]@B).clip(0,1),p[t:t+64//d,l])
        b=96;T=x[b*64:b*64+64];last=x[b*64-1]
        W=np.split(state[b,0,:51].copy(),[33,42]);X,Z=forward(T,last,W)
        assert np.allclose(np.vstack(Z),state[b,0,51:])
        rng=np.random.default_rng(66);B=[rng.normal(size=(5,16)) for _ in Z]
        def loss():
            U=forward(T,last,W)[1]
            return sum(((bias(z[:-1])@q-T[2*d-1::d])**2).sum()/2/(len(z)-1) for d,z,q in zip([1,2,4],U,B))
        D=[np.vstack([(bias(z[:-1])@q-T[2*d-1::d])@q[:-1].T/(len(z)-1),np.zeros(4)]) for d,z,q in zip([1,2,4],Z,B)]
        for w,g in zip(W,adjoint('Joint',X,Z,D,W)):
            for ix in np.ndindex(w.shape):
                old=w[ix];w[ix]=old+1e-5;a=loss();w[ix]=old-1e-5;c=loss();w[ix]=old
                assert np.isclose((a-c)/2e-5,g[ix],atol=1e-7)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([766,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(5),a[[3,4],:,1:4].round(6),a[[5,6,15,16],1,1:3].round(6))
for i in [3,4]:
    for j in range(1,6):print(i,j,np.flatnonzero(d[:,i,j]<=0))
