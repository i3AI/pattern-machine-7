from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m=stream(k)
    d=dict(np.load(here/f'raw{k}.npz'))
    assert (m.sum(2)==6).all() and np.allclose(d['Z'][:,6],x)
    assert np.allclose(d['Z'].transpose(0,2,3,1)[m],x[m,None])
    with np.load(here.parent/f'853/raw{k}.npz') as old:
        assert np.array_equal(d['W'][0],old['fast'][4,0])
        if k==0:
            z=np.where(m,x,88.)
            z[201:]=99
            alt=learn(old,z[:202],m[:202])
            assert np.array_equal(alt['P'][:201,:,:6],d['P'][:201,:,:6])
            i=111
            w=d['W'][i];t=d['past'][i];s=d['prior'][i]
            def objective(y):
                buf=np.vstack([t,y])
                a=sum(np.square(y[j]-w@np.r_[buf[j:j+2].ravel(),1]).sum() for j in range(8))/2
                b=4*np.square(y.mean(0)-s).sum()
                return np.array([a+b,a,b])
            y=d['Z'][i,3]-.5
            g=grad(np.tile(y,(3,1,1,1)),t[None],w[None],s[None])[:,0]
            for j,delta in enumerate(np.eye(96).reshape(96,8,12)*1e-6):
                assert np.allclose((objective(y+delta)-objective(y-delta))/2e-6,g.reshape(3,-1)[:,j],atol=1e-7)
    for j in range(3):
        ix=np.r_[np.arange(768+128*j,895+128*j),np.arange(1152+128*j,1279+128*j)]
        t=d['Z'][ix,:,-2:]-.5
        for step in range(4):
            p=np.clip(np.einsum('bij,bkj->bki',d['W'][ix+1],np.concatenate([t.reshape(len(ix),7,24),np.ones((len(ix),7,1))],2))+.5,0,1)
            t=np.stack([t[:,:,1],p-.5],2)
            if step in [0,3]:assert np.allclose(p,d['P'][ix,step//3])
        for h in range(3):
            if h==2:e=(d['Z'][ix].transpose(0,2,3,1)[~m[ix]]-x[ix][~m[ix],None])**2
            else:e=((d['P'][ix,h]-x[ix+1,None,3*h])**2).mean(2)
            assert np.allclose(e.mean(0),r['cost'][3*j+h])
            for ex in r['data'][3*j+h]:
                i=ex['i']
                assert i in ix and np.array_equal(ex['truth'],x[i] if h==2 else x[i+1,h*3])
                assert np.array_equal(ex['pred'],d['Z'][i] if h==2 else d['P'][i,h])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([854,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(9):print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,5]<=0))
