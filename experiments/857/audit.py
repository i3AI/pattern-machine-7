from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m=stream(k)
    D=dict(np.load(here/f'raw{k}.npz'))
    with np.load(here.parent/f'856/raw{k}.npz') as old:
        q=np.r_[old['buf'][-2:].ravel(),1,old['prior'],old['up']]
        assert np.allclose(np.clip(.5+old['upper']@q,0,1),D['S'][0])
    for c,(p,y,n) in enumerate([(D['P'].reshape(-1,12),x.reshape(-1,12),1024),(D['S'],x.mean(1),128)]):
        d={name[:-1]:val for name,val in D.items() if name.endswith(str(c))}
        R=d['risk'];h=d['chosen'];v=d['label']
        assert (h.sum(2)==3).all() and (v.sum(1)==3).all()
        assert (np.where(h,R,np.inf).min(2)>=np.where(h,-1,R).max(2)).all()
        assert np.allclose(d['inspect'],np.where(h,y[:,None],p[:,None]))
        a=d['var'][:,None,None]
        assert np.allclose(d['fuse'],(a*p[:,None]+R*(y+d['noise'])[:,None])/(a+R))
        if k==0:
            z=np.where(v,y,71.)
            z[256:]=8
            alt=risk(p,z,k,c)
            assert np.array_equal(alt['risk'][:257],R[:257])
            w=np.zeros((12,49))
            prev=np.zeros((2,12));last=np.zeros(12)
            for i in range(256):
                q=np.r_[prev.ravel(),1,last,p[i]*(1-p[i])-.125]
                f=np.clip(.125+w@q,.0001,1)
                assert np.allclose(f,R[i,0])
                e=(p[i]-y[i])**2
                w+=.175*np.outer((e-f)*v[i],q)/(1+q@q)
                prev[0]=prev[1];prev[1]=(e-.125)*v[i];last=f-.125
        for j in range(3):
            ix=np.r_[np.arange(n)+(6+j)*n,np.arange(n)+(9+j)*n]
            for l,name in enumerate(['inspect','fuse']):
                row=6*c+2*j+l
                b=d[name]
                assert np.allclose(((b[ix]-y[ix,None])**2).mean((0,2)),r['cost'][row])
                for ex in r['data'][row]:
                    i=ex['i']
                    assert i in ix and np.array_equal(ex['truth'],y[i]) and np.array_equal(ex['pred'],b[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([857,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(5))
for i in range(12):print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,3]<=0))
print(np.mean([r['diag'] for r in rows],0)[:,:,[0,1,3]].round(5))
