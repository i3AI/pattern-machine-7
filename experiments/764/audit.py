from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,_=source(k);t=np.arange(7,len(x),4)
    ix=load('index');v=load('votes');p=load('priors');z=load('pred')
    assert np.array_equal(ix,np.random.default_rng([764,k]).random((len(t),16)).argsort(1))
    for j in range(3):
        q=np.load(here.parent/'763'/f'p{j}_{k}.npy')
        assert np.array_equal(v[:,:,j],q[t//(2**j)-1,0])
    y=x[t[:,None],ix[:,8:]]
    raw=np.stack([A[:,a[8:]] for A,a in zip(p,ix)]).clip(0,1)
    raw=np.concatenate([raw,raw[:,:1]],1)
    assert np.array_equal(raw[:,0],z[:,5])
    for i in range(10):
        I=np.flatnonzero(t//4480==i%5);out=z if i<5 else raw
        e=((out[I]-y[I,None])**2).mean(2);assert np.allclose(s[k,i],e.mean(0))
        for o in r['data'][i]:
            a=(o['t']-7)//4
            assert a in I and np.allclose(o['pred'],out[a]) and np.allclose(o['true'],y[a]) and np.allclose(o['shown'],x[t[a],ix[a,:8]])
        assert np.isclose(e[I==a,0],e[:,0].max())
    for b in [1,70,212,349]:
        a=np.flatnonzero(t//64==b)[0];D=v[:a]-x[t[:a],:,None]
        Q=np.stack([np.linalg.inv(A.T@A+.5*np.eye(3))@np.ones(3) for A in D.transpose(1,0,2)])
        assert np.allclose(Q/Q.sum(1,keepdims=True),load('weights')[b])
        A=x[t[:a],None]-p[:a];m=A.mean(0);L=ix[a,:8];H=ix[a,8:]
        for j in range(5):
            R=A[:,j]-m[j];V=R[:,L]
            B=np.linalg.solve(V.T@V+.5*np.eye(8),V.T@R[:,H])
            assert np.allclose(z[a,j],(p[a,j,H]+m[j,H]+(x[t[a],L]-p[a,j,L]-m[j,L])@B).clip(0,1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([764,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6),a[3:5,:,1:4].round(6))
for i in (3,4):
    for j in range(1,6):print(i,j,np.flatnonzero(d[:,i,j]<=0))
