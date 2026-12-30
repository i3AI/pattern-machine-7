from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    D=np.load(here/f'raw{k}.npz')
    B,H,U,P,W,M=[D[h] for h in 'BHUPWM']
    X,Y,T,long,s,delay=clocks(k)
    t=delay[4096:];held=long[np.arange(4096,8192),s[4096:]]
    assert (long[:4096].sum(1)!=2).all() and (long[4096:].sum(1)==2).all()
    assert 8 not in delay[:4096] and all((t==i).sum()==1024 for i in [1,4,8,16])
    truth=T[np.arange(len(s)),1,s]
    assert np.isfinite(P).all() and W.min()>=0 and W.max()<=1
    assert np.allclose(P,(1-W[:,:,None,None])*B[4096:,None]+W[:,:,None,None]*H[4096:,None])
    assert np.allclose(W[:,3],.9**t) and (W[:,4]==1).all() and (W[:,5]==0).all()
    err=np.square(P-truth[4096:,None]).reshape(4096,7,16).mean(2)
    for h,mask in enumerate([t>1,t==1,t==4,t==8,t==16]):
        ids=np.flatnonzero(mask)
        assert np.allclose(err[mask].mean(0),r['cost'][h])
        for l in range(2):assert np.allclose(W[mask&(held==l)].mean(0),r['hit'][h][l])
        for ex,i in zip(r['data'][h],[ids[0],ids[err[mask,0].argmax()]]):
            assert ex['i']==i and np.array_equal(ex['pred'],P[i]) and np.array_equal(ex['truth'],truth[i+4096])
            assert np.array_equal(ex['observed'],T[i+4096,0,s[i+4096]]) and np.array_equal(ex['w'],W[i])
    moments=np.einsum('bsij,bsik->bsjk',X[:,0],Y[:,0]).reshape(len(M),64)/4
    phi=np.array([{1:[1,0,0],4:[0,1,0],8:[0,.5,.5],16:[0,0,1]}[u] for u in delay])
    for index,f in [(0,M.reshape(len(M),64)),(1,None),(2,None),(6,moments)]:
        feat=np.full((len(M),1),2.) if f is None else np.column_stack([f,np.full(len(M),2.)])
        if index!=2:feat=np.hstack([feat*x[:,None] for x in phi.T])
        for j in range(4):
            rows0=np.flatnonzero(s[:4096]==j);test=s[4096:]==j
            a=feat[rows0];delta=(H-B)[rows0].reshape(len(a),16)
            b=(truth-B)[rows0].reshape(len(a),16)
            norm=np.linalg.norm(delta,axis=1)
            design0=a*norm[:,None]
            target=np.sum(b*delta,1)/np.maximum(norm,1e-20)
            sol=np.linalg.solve(design0.T@design0+.01*len(a)*np.eye(a.shape[1]),design0.T@target)
            assert np.allclose(np.clip(feat[4096:][test]@sol,0,1),W[test,index])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([828,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[0].round(6));print(a[1,3],a[3,1])
print(np.mean([r['hit'] for r in rows],0).round(3))
for i in range(1,7):print(i,np.flatnonzero(d[:,0,i]<=0))
