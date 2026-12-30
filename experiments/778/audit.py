from run import *
rows=json.loads((here/'results.json').read_text());s=np.load(here/'scores.npy')
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-12)
for k,r in enumerate(rows):
    p,S,R,z,a,h,g,loss=[np.load(here/f'{key}{k}.npy') for key in keys+['loss']]
    assert not z[:,2].any() and not z[194,1,:2].any() and not z[194,0,:2].any() and z[195,0,:2].any()
    print(k,np.linalg.norm(g[194,1,:2]).round(3),np.linalg.norm(z[195,1,:2]).round(3))
    assert np.allclose(S[:194,0],S[:194,1])
    rng=np.random.default_rng([778,k,1]);mx=[]
    D=np.zeros((5,4));power=np.zeros(5);relay=D.copy();leaf=np.zeros((5,4,4))
    for b,(x,y,v,truth) in enumerate(stream(k)):
        candidate=unit(rng.normal(size=(4,4)))
        assert np.allclose(S[b,4],truth)
        if b%8==7:assert np.allclose(S[b,3],candidate)
        if b==194:assert np.allclose(S[195,0,:2],candidate[:2])
        assert np.allclose(z[b],(x[None]*S[b,:,:,None]).sum(-1))
        assert np.allclose(a[b],(z[b]*R[b,:,:,None]).sum(1))
        assert np.allclose(p[b],a[b,:,:,None]*(D/(power[:,None]+.5))[:,None])
        D=.9*D+a[b]@y;power=.9*power+(a[b]**2).sum(1)
        assert np.allclose(h[b],unit(D)@y.T)
        relay=.9*relay+(z[b]*h[b,:,None]).sum(-1)
        assert np.allclose(g[b],np.sign(relay)[:,:,None]*h[b,:,None])
        leaf=.9*leaf+(x[None]*g[b,:,:,:,None]).sum(2)
        if b<321:
            check=np.linalg.norm(leaf[:2],axis=2)>1e-12
            if b==194:check[0,:2]=False
            assert np.allclose(unit(leaf[:2])[check],S[b+1,:2][check])
        e=p[b]-y;err=np.stack([((e*v).sum(-1))**2,(e*e).mean(2)])
        assert np.allclose(loss[b],err.mean(2));mx.append(err[:,0].max(1))
        for pair in r['data']:
            for o in pair:
                if o['b']==b:
                    t=o['t'];assert np.allclose(o['x'],x[:,t]) and np.allclose(o['true'],y[t]) and np.allclose(o['pred'],p[b,:,t]) and np.allclose(o['down'],g[b,:,:,t])
    for j,(lo,hi) in enumerate(phases):
        assert np.allclose(s[k,2*j:2*j+2],loss[lo:hi].mean(0))
        for h in range(2):
            o=r['data'][2*j+h][1];e=np.array(o['pred'][0])-o['true']
            assert np.isclose((e@o['axis'])**2 if not h else (e**2).mean(),np.max(np.array(mx)[lo:hi,h]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([778,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(s,v)
print(v.mean(0).round(6))
for i in (0,6,8):
    for j in range(1,5):print(i,j,a[i,j,1:3].round(6),np.flatnonzero(d[:,i,j]<=0))
