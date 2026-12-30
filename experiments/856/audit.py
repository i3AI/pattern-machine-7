from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    d=dict(np.load(here/f'raw{k}.npz'))
    x,m=stream(k)
    assert (m.sum(2)==6).all() and (m[1536:]==m[1536:,:1]).all()
    assert d['ids'].max()<384 and (np.diff(d['scores'])<0).all()
    assert len(d['scores'])==1+(d['selected'][0]>=0).sum()
    with np.load(here.parent/f'855/raw{k}.npz') as old:
        q=np.r_[old['buf'][-2:].flatten(),1,old['prior'][0],old['up'][0]]
        assert np.allclose(np.clip(.5+old['upper'][0]@q,0,1),d['S'][0])
        b=np.r_[old['tail'][-2:].flatten(),1,old['last'][0],d['S'][0]-.5]
        assert np.allclose(np.clip(.5+old['fast'][0]@b,0,1),d['P'][0,0])
        if k==0:
            z=np.where(m,x,19.)
            z[1600:]=8
            alt=live(old,z[:1601],m[:1601])
            assert np.array_equal(alt['state'],d['state'][:1601])
            alt=ask(d['state'],z,m,k)
            for name in alt:assert np.array_equal(alt[name],d[name])
    z=np.where(m,x-.5,0)*2
    change=z[:,4:].mean(1)-z[:,:4].mean(1)
    temp=change[d['ids']]
    assert np.allclose(temp/np.linalg.norm(temp,axis=1,keepdims=True),d['templates'])
    def solve(q,y):
        return np.linalg.lstsq(np.vstack([q,np.eye(q.shape[1])*np.sqrt(.01*len(q))]),np.vstack([y,np.zeros((q.shape[1],y.shape[1]))]),rcond=None)[0]
    q=np.c_[d['state'],np.ones(len(x))]
    w=solve(q[384:768],np.maximum(change[384:768]@d['templates'].T,0))
    assert np.allclose(w,d['weights']) and np.allclose(np.maximum(q@w,0),d['ans'])
    ix=np.setdiff1d(np.arange(1152,1536),[1279,1407,1535])
    for i in range(7):
        f=d['channels'][:,i] if i<6 else d['state']
        q=np.c_[(f-f[ix].mean(0))/np.maximum(f[ix].std(0),1e-6),np.ones(len(f))]
        w=solve(q[ix],(z[ix+1]-z[ix]).mean(1))
        assert np.allclose(q@w,d['pred'][:,i])
    for j in range(3):
        ix=np.r_[np.arange(1536+j*128,1663+j*128),np.arange(1920+j*128,2047+j*128)]
        y=(x[ix+1]-x[ix]).mean(1);p=d['pred'][ix];a,b=d['pair'][ix].T
        reg=np.maximum(y[np.arange(len(ix)),a],y[np.arange(len(ix)),b])[:,None]-np.where(p[np.arange(len(ix)),:,a]>=p[np.arange(len(ix)),:,b],y[np.arange(len(ix)),a,None],y[np.arange(len(ix)),b,None])
        assert np.allclose(reg.mean(0),r['cost'][2*j])
        assert np.allclose(((p-y[:,None])**2).mean((0,2)),r['cost'][2*j+1])
        for pair in r['data'][2*j:2*j+2]:
            for e in pair:
                i=e['i'];assert i in ix and np.array_equal(e['pred'],d['pred'][i]) and np.allclose(e['truth'],y[list(ix).index(i)])
    print(len(d['scores'])-1,end=' ')
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([856,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(np.mean([r['base'] for r in rows],0).round(5))
print(v.mean(0).round(6))
for i in range(6):print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,7]<=0))
