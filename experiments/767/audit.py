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
        ref=here.parent/'766'
        assert np.array_equal(state,np.load(ref/f'state{k}.npy'))
        assert np.array_equal(p[:,:,][:,[6,7]],np.load(ref/f'p{j}_{k}.npy')[:,[0,5]])
        assert np.allclose(p[:,4],p[:,5],atol=1e-11)
        slots=load(f'slot{j}_');rng=np.random.default_rng([767,k,j])
        assert np.array_equal(slots,np.r_[np.arange(512),rng.integers(513+np.arange(len(slots)-512))])
        if k==0:
            X=np.pad(x,((d,0),(0,0)))[np.arange(d-1,len(x),d)[:,None]+np.arange(d+1)]
            bank=np.full(512,-1)
            for q,slot in enumerate(slots):
                if slot<512:bank[slot]=q
                if q+2 not in [b*64//d for b in (1,69,140,216,349)]:continue
                t=q+2;b=t*d//64;I=bank[bank>=0];Y=x[(I+2)*d-1]
                assert max((I+2)*d-1)<64*b
                for l in range(4):
                    A=state[:,l,[51,115,147][j]:[115,147,163][j]].reshape(-1,4)
                    def code(v):
                        W=np.split(state[b,l,:51],[33,42])
                        z=np.stack([np.tanh(np.r_[v[i],v[i+1],1]@W[0]) for i in range(d)])
                        for h in range(j):z=np.tanh(np.column_stack([z.reshape(-1,8),np.ones(len(z)//2)])@W[h+1])
                        return z[0]
                    assert np.allclose(code(X[t]),A[t])
                    if l==0:
                        for u,codes in enumerate([np.stack([code(X[i]) for i in I]),A[I]]):
                            M=np.column_stack([codes,np.ones(len(I))])
                            B=np.linalg.solve(M.T@M+.5*np.eye(5),M.T@Y)
                            assert np.allclose((np.r_[A[t],1]@B).clip(0,1),p[t,u])
        for phase,L in [(q,4480) for q in range(5)]+([(2,512),(4,512)] if j==2 else []):
            t=np.arange(phase*4480+d-1,phase*4480+L-d,d)
            e=((p[t//d]-x[t+d,None])**2).mean(2)
            assert np.allclose(e.mean(0),s[k,i])
            for o in r['data'][i]:
                a=o['t'];assert a in t and np.allclose(o['x'],x[max(0,a-2*d+1):a+1]) and np.allclose(o['pred'],p[a//d]) and np.array_equal(o['true'],x[a+d])
            assert np.isclose(e[(t==a),0],e[:,0].max());i+=1
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([767,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0)[[3,4,5,6,15,16]].round(6))
for i in (3,4,5,6,15,16):
    for j in ([1,2,3,6,7] if i<5 else [1,6] if i<7 else [2]):
        print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
