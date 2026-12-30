from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,ids=source(k);state=load('state')
    assert np.array_equal(x,load('x')) and np.array_equal(ids,load('ids')) and len(set(ids))==960 and not seen.intersection(ids)
    seen.update(ids)
    U=state[...,:16]
    assert np.allclose(U@U,U) and np.allclose(np.trace(U,axis1=-1,axis2=-2),np.array([4,4,4,16,16])[None,:,None])

    i=0
    for j in (2,1,0):
        p=load(f'p{j}_');d=2**j
        old=np.load(here.parent/'763'/f'p{j}_{k}.npy')
        assert np.array_equal(old[:,[0,3]],p[:,[1,4]])
        if j==0:assert np.allclose(p[:,:4],p[:,:1])
        for phase,L in [(q,4480) for q in range(5)]+([(2,512),(4,512)] if j==2 else []):
            t=np.arange(phase*4480+d-1,phase*4480+L-d,d)
            e=((p[t//d]-x[t+d,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,i])
            for o in r['data'][i]:
                a=o['t'];assert a in t and np.allclose(o['x'],x[max(0,a-2*d+1):a+1]) and np.allclose(o['pred'],p[a//d]) and np.array_equal(o['true'],x[a+d])
            assert np.isclose(e[(t==a),0],e[:,0].max());i+=1
    if k==0:
        for l in range(4):
            z=x
            for j in range(3):
                d=2**j;p=load(f'p{j}_')
                F=np.column_stack([np.vstack([np.zeros(16),x[:-1]]),x]) if j==0 else z.reshape(-1,32)
                X=np.column_stack([F,np.ones(len(F))]);Y=x[2*d-1::d]
                for b in [1,70,141,217,349]:
                    t=b*64//d;A=X[:t-1];V=Y[:t-1]
                    B=np.linalg.solve(A.T@A+.5*np.eye(33),A.T@V)
                    assert np.allclose((X[t:t+64//d]@B).clip(0,1),p[t:t+64//d,l])
                    assert np.allclose(state[b,l,j,:,16],V.mean(0))
                    if l<3:
                        S=np.cov((A@B).T)
                        assert np.allclose(np.trace(U[b,l,j]@S),np.linalg.eigvalsh(S)[-4:].sum())
                if l in [0,3]:F[:,16:]=p[:,l]
                if l==2:F[:,16:]=(F[:,:16]+F[:,16:])*.5
                z=np.vstack([(q-h[:,16])@h[:,:16]+h[:,16] for q,h in zip(F[:,16:].reshape(350,-1,16),state[:,l,j])])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([765,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[[3,4,10,11],:,1:4].round(6))
for i in [3,4,10,11]:
    for j in [1,2,4]:print(i,j,np.flatnonzero(d[:,i,j]<=0))
print('wide minus full',np.quantile((v[:,3:5,3]-v[:,3:5,4])[idx].mean(1),[.025,.975],0))
