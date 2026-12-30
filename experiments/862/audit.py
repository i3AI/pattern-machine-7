from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,p=sample862(k)
    assert (m.sum(4)==6).all() and (m[:,256:]==m[:,256:,:,:1]).all()
    for j in range(3):
        d=dict(np.load(here/f'raw{k}_{j}.npz'))
        assert np.array_equal(x[j,:,1][:,:,p[j].argsort()],x[j,:,0])
        if k==0:
            with np.load(here.parent/f'861/raw{k}.npz') as old:
                w,u=[np.stack([old[a][2],old[b][7*j+2]]) for a,b in [('init','fast'),('slow','upper')]]
                z=np.where(m[j],x[j],23);z[80:]=12.
                alt=runpair(z[:81],m[j,:81],p[j],w,u)
                assert np.array_equal(alt['P'][:641],d['P'][:641])
                assert np.array_equal(alt['S'][:81],d['S'][:81])
        for side in [0,1]:
            for l,(key,msg,weights,s) in enumerate([('P','MF','WF',64),('S','MS','WS',8)]):
                y=x[j,:,side].mean(1) if l else x[j,:,side].reshape(-1,12)
                v=m[j,:,side];h=v.any(1) if l else v.reshape(-1,12)
                obs=.5+np.where(v,x[j,:,side]-.5,0).sum(1)/np.maximum(1,v.sum(1)) if l else y
                out=d[key][:,side];own=out[:,5];peer=d[key][:,1-side,5]
                assert np.array_equal(d[msg][:,side,0],peer)
                assert np.allclose(out[:,4],(own+peer[:,p[j] if side else p[j].argsort()])/2)
                if k==0:
                    for i in [s*17,s*47]:
                        for group in range(4):
                            q=np.c_[own-.5,d[msg][:,side,group]-.5,np.ones(len(y))]
                            ix=np.arange(i-16*s,i);ix=ix[h[ix,0]]
                            a=q[ix]
                            w=np.linalg.lstsq(np.vstack([a,np.eye(25)*np.sqrt(.01*len(a))]),np.r_[obs[ix,0]-own[ix,0],np.zeros(25)],rcond=None)[0]
                            assert np.allclose(d[weights][i//s,side,group,0],w)
                            assert np.isclose(np.clip(own[i,0]+q[i]@w,0,1),out[i,group,0])
                n=4*j+2*side+l
                assert np.allclose(((out-y[:,None])**2)[len(y)//2:].mean((0,2)),r['cost'][n])
                for ex in r['data'][n]:
                    i=ex['i'];assert i>=len(y)//2 and np.array_equal(ex['pred'],out[i]) and np.array_equal(ex['truth'],y[i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([862,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.array_equal(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6))
for i in range(12):print(i,a[i,1:,1].round(6),np.flatnonzero(d[:,i,2]<=0))
