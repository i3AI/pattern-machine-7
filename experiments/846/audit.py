from run import *
rows=json.loads((here/'results.json').read_text())
acc=[]
for k,r in enumerate(rows):
    d=dict(np.load(here/f'raw{k}.npz'))
    x,m,rules,ref=stream(k)
    assert (m.sum(3)==6).all() and (rules[:1632].sum(1)<2).all() and rules[1632:2016].all() and (rules[2016:].sum(1)<2).all()
    with np.load(here.parent/f'845/raw{k}.npz') as old:
        assert np.array_equal(old['probes'][-1],d['probes'])
        if k==0:
            z=x.copy();z[~m]=77;z[1632:,:,5:]=88
            alt=learn(old['fast'][0],z,m,rules)
            for key in alt:assert np.array_equal(alt[key],d[key])
    u=m[:,:,1:5]&m[:,:,:4]
    vote=np.where(u,np.where(x[:,:,1:5]==x[:,:,:4],1,-1),0).sum(3)/np.maximum(u.sum(3),1)
    assert np.allclose(d['votes'],vote)
    acc.append([max((d[key][1632:]==rules[1632:]).mean(),(d[key][1632:]!=rules[1632:]).mean()) for key in ['local','sens']])
    for j,h in enumerate([5,7]):
        for i,(f,g,n) in enumerate(design(d['feat'],vote.mean(2),d['local'],d['sens'],rules)):
            a,b=[(0,1536),(1536,1632)][j]
            t=f.shape[1];v=f.reshape(-1,f.shape[-1])
            pred=np.empty((768*t,24//t))
            for l in range(n):
                w=d[f'w{i}_{j}_{l}']
                sel=g[1632:].ravel()==l
                pred[sel]=v[1632*t:][sel]@w.T
                if k==0:
                    train=g[a:b].ravel()==l
                    if not train.any():train[:]=True
                    idx=train&m[a:b,:,h].reshape(len(train),-1)[:,0]
                    q=v[a*t:b*t][idx];y=x[a:b,:,h].reshape(len(train),-1)[idx,0]*2-1
                    p=np.linalg.lstsq(np.vstack([q,np.eye(q.shape[1])*np.sqrt(.01*len(q))]),np.r_[y,np.zeros(q.shape[1])],rcond=None)[0]
                    assert np.allclose(w[0],p)
            assert np.allclose(np.clip(.5+.5*pred.reshape(-1,2,12),0,1),d['P'][:,j,i])
        for l in range(2):
            b=np.arange(l*384,l*384+384)
            y=x[b+1632,:,h]
            e=(d['P'][b,j]-y[:,None])**2
            assert np.allclose(e.mean((0,2,3)),r['cost'][2*l+j])
            for ex in r['data'][2*l+j]:
                i=ex['i']
                assert i-1632 in b and np.array_equal(ex['truth'],x[i,:,h]) and np.array_equal(ex['pred'],d['P'][i-1632,j])
                assert np.array_equal(ex['x'],np.where(m[i,:,:5],x[i,:,:5],-1))
print(np.mean(acc,0))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([846,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(4):print(i,a[i,1:,1:3].round(6),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in [1,2,3,5]])
