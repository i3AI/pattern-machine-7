from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    P,W,S,M,F=[D[h] for h in ['P','edges','scores','msg','four']]
    y,perm,_=stream(k);x,g,seen=mixed(k,perm)
    assert (seen.sum(1)==6).all()
    assert np.isfinite(P).all()
    msg=((D['one'][:,:15]-x[:,1:16,None])**2).mean(1).transpose(0,2,1)
    assert np.allclose(M,(msg-msg.mean(2,keepdims=True))*seen[:,:,None])
    assert np.allclose(S[:,0],W@M+M)
    assert np.allclose((S-S[:,:1])*seen[:,None,:,None],0)
    assert np.array_equal(P.transpose(0,3,1,2)[seen],np.repeat(P.transpose(0,3,1,2)[seen][:,:,:1],6,2))
    wt=np.exp(-S/.01);wt/=wt.sum(3,keepdims=True)
    assert np.allclose(P,np.einsum('ctsj,cmjs->ctmj',F[:,16:28],wt))
    for i in [12,49,96,135,191]:
        for j in np.flatnonzero(~seen[i]):
            ids=np.flatnonzero(seen[:,j]&(np.arange(192)>=i-48)&(np.arange(192)<i))
            if not len(ids):continue
            a=M[ids].transpose(0,2,1).reshape(-1,12).copy()
            b=a[:,j].copy();a[:,j]=0
            sol=np.linalg.lstsq(np.vstack([a,np.sqrt(.0001*len(a))*np.eye(12)]),np.r_[b,np.zeros(12)],rcond=None)[0]
            assert np.allclose(sol,W[i,j])
            h=np.arange(12)!=j
            f=D['raw'][ids][:,h].reshape(len(ids),33)
            t=D['raw'][i,h].ravel()@f.T@np.linalg.solve(f@f.T+.01*len(f)*np.eye(len(f)),M[ids,j])
            assert np.allclose(t,S[i,5,j])
    for l,b in enumerate([np.r_[48:96,144:192],np.arange(48,96),np.arange(144,192),np.arange(96,112)]):
        err=(P[b]-x[b,20:,None])**2
        assert np.allclose(err.transpose(0,3,1,2)[~seen[b]].mean((0,1)),r['cost'][l])
        u,j=np.where(~seen[b]);same=g[b[u]]==g[b[u],j,None]
        weights=W[b[u],j]
        assert np.allclose([weights[same&(np.arange(12)!=j[:,None])].mean(),weights[~same].mean()],r['gap'][l])
        for e in r['data'][l]:
            i,t,j=e['i'],e['t'],e['j']
            assert not seen[i,j] and np.array_equal(e['pred'],P[i,t]) and np.array_equal(e['truth'],x[i,t+20])
            assert np.allclose(e['w'],wt[i,:,j])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([833,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
g=np.array([r['gap'] for r in rows])
print(v.mean(0).round(6));print(a[:3,:,1:3].round(6))
print(g.mean(0));print(np.percentile((g[:,:,0]-g[:,:,1])[idx].mean(1),[2.5,97.5],axis=0))
for i in range(1,6):print(i,np.flatnonzero(d[:,0,i]<=0))
