from run import *
from pm7.integrated.r773.unit import group,neighbors
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy');seen=set()
for k,r in enumerate(rows):
    def load(key):return np.load(here/f'{key}{k}.npy')
    x,y,ids=source(k);C=load('label');P=load('ink')
    assert np.array_equal(ids,load('ids')) and len(set(ids))==3072 and not seen.intersection(ids)
    seen.update(ids)
    slots=np.random.default_rng([773,k,1]).integers(513+np.arange(1536))
    for t in range(16):
        a=np.arange(min((t+1)*128,512))
        for j,i in enumerate(slots[:max(0,(t+1)*128-512)]):
            if i<512:a[i]=512+j
        assert np.array_equal(a,load(f'bank{t}_'))
    X=x[2048:]
    if k==0:
        for j,name in enumerate(names):
            b=Unit(k,name);b.train(x[a])
            assert np.allclose(b.encode(X),load(f'full{j}_'))
            alt=X.copy();alt[:,8:]=1-alt[:,8:]
            if j<3:assert np.allclose(b.encode(alt)[:,:16],load(f'top{j}_'))
            assert np.allclose(b.encode(alt[:,:8]),load(f'top{j}_'))
            if not j:
                z=x[a,...,None]
                for m,U in b.layers:
                    z=group(z)-m;A=z.reshape(-1,len(m));Y=neighbors(z).reshape(len(A),-1)
                    G=A.T@A;B=np.linalg.solve(G+.5*np.eye(len(m)),A.T@(Y-Y.mean(0)))
                    V=np.linalg.svd(A@B,full_matrices=False)[2][:U.shape[1]].T
                    assert np.allclose((np.eye(len(m))-U@U.T)@B@V,0,atol=1e-7)
                    z=z@U
    for i,n in enumerate([256,32]):
        for j in range(5):
            for key,target,out in [('full',np.eye(10)[y[2048:]],C),('top',X[:,8:].reshape(1024,-1),P)]:
                F=load(f'{key}{j}_');Z=F-F[:n].mean(0);A=Z[:n];m=target[:n].mean(0)
                V=Z[256:]@A.T@np.linalg.solve(A@A.T+.5*np.eye(n),target[:n]-m)+m
                if key=='top':V=V.clip(0,1)
                assert np.allclose(V,out[i,:,j])
        for h,E in enumerate([C[i].argmax(2)!=y[2304:,None],((P[i]-x[2304:,None,8:].reshape(768,1,-1))**2).mean(2)]):
            assert np.allclose(E.mean(0),s[k,2*i+h])
            for o in r['data'][2*i+h]:
                q=o['i'];assert o['true']==y[q+2304] and np.array_equal(o['x'],x[q+2304]) and np.allclose(o['ink'],P[i,q]) and np.allclose(o['pred'],C[i,q])
            assert E[q,0]==E[:,0].max()
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([773,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in range(2):
    for j in range(1,5):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
