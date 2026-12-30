from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    y,m,X,Y=stream(k)
    D=dict(np.load(here/f'raw{k}.npz'))
    with np.load(here.parent/f'837/raw{k}.npz') as z:base=restore(z)
    P=D['P'];Q=D['Q']
    assert np.isfinite(P).all() and np.allclose(D['W'][5],base.fast)
    assert np.array_equal(D['obs'],np.where(m,y,0.))
    assert np.array_equal(Q[2:,:12],np.where(m,y-.5,0.)[:-2])
    rgen=np.random.default_rng([838,k,1]);memory=[]
    if k==0:
        check=advance(restore(vars(base)),y,m)
        assert np.allclose(P[:,4],check['F']) and np.allclose(D['W'][4],check['fast'])
        W=np.repeat(base.fast[None],6,0)
    for i in range(len(y)):
        if k==0:
            assert np.allclose(np.clip(.5+W@Q[i],0,1),P[i])
            prior=W.copy()
            W+=(((y[i]-P[i])*m[i])*np.array([.35,.35,.35,.175,.35,0])[:,None])[:,:,None]*Q[i]/(1+Q[i]@Q[i])
        if i>=8 and i%4==3:
            idx=np.array(memory)[rgen.choice(len(memory),8,replace=False)]
            line=D['logs'][(i-11)//4]
            assert line[0]==i and np.array_equal(idx,line[1:9]) and max(idx)<i
            assert np.array_equal(line[9:12],idx[[line[12:20].argmax(),0,idx.argmax()]])
            if k==0:
                def loss(w):
                    p=np.clip(.5+np.einsum('ijd,td->itj',w[:3],Q[idx]),0,1)
                    return np.sum(m[idx]*(y[idx]-p)**2,axis=2)/m[idx].sum(1)
                assert np.allclose((loss(W)-loss(prior)).ravel(),line[12:])
                for j,h in enumerate(line[9:12].astype(int)):
                    e=(y[h]-np.clip(.5+W[j]@Q[h],0,1))*m[h]
                    W[j]+=.35*np.outer(e,Q[h])/(1+Q[h]@Q[h])
        if i<256:memory.append(i)
        else:
            a=rgen.integers(i+1)
            if a<256:memory[a]=i
    assert np.array_equal(D['memory'],memory)
    for j in range(2):
        assert np.allclose(np.clip(.5+np.einsum('sid,mjd->simj',X[j],D['history'][j]),0,1),D['test'][j])
    for h,(a,b,t) in enumerate(cases(y,m,X,Y,D)):
        e=((b-t[:,None])**2).mean(2)
        assert np.allclose(e.mean(0),r['cost'][h])
        for ex,i in zip(r['data'][h],[0,e[:,0].argmax()]):
            assert np.array_equal(ex['pred'],b[i]) and np.array_equal(ex['truth'],t[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([838,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for j in (0,1,2):
    for l in (4,5):
        print(j,l,np.percentile((v[:,:,j]-v[:,:,l])[idx].mean(1),[2.5,97.5],axis=0)[:,[0,3,6,8,10]].round(6))
print(a[[0,3],1:4,1:3].round(5))
for h in [0,3]:print(h,[np.flatnonzero(d[:,h,i]<=0).tolist() for i in range(1,5)])
