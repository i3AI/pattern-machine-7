from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
 for off,n in [(0,36),(4,72)]:
    x,g,s,c,state,m,p=source(k,n)
    old=dict(np.load(here.parent/f'889/raw{k}_{n}.npz'))
    d=dict(np.load(here/f'raw{k}_{n}.npz'));rot=d['rot']
    assert np.allclose(rot@rot.T,np.eye(len(rot)))
    a=old['cmd']@rot;b=old['base'][::8];y=old['x']
    if k==0:
        alt=np.where(m,y,100.);alt[1024*8:]=200
        altcmd=a.copy();altcmd[1024:]=0
        assert np.allclose(directions(alt,m,b,altcmd,c@rot)['shifts'][:1025],d['shifts'][:1025])
        assert np.allclose(directions(y,m,b,old['cmd'],c)['shifts'][:,:2],d['shifts'][:,:2])
    obs=m.reshape(-1,8,n);v=obs.any(1)
    z=(y.reshape(-1,8,n)*obs).sum(1)/obs.sum(1).clip(1)-b
    for t in [768,1280,1504]:
        D=d['dirs'][t//32-1];ids=d['contacts'][t//32-1]
        for j in [0,n-1]:
            ix=np.where(v[t-512:t,j])[0]+t-512
            u=a[ix]-a[ix].mean(0)
            w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(ix))]),np.r_[z[ix,j]-z[ix,j].mean(),np.zeros(u.shape[1])],rcond=None)[0]
            assert np.allclose(w/np.linalg.norm(w),D[j])
            assert np.allclose(d['shifts'][t,4,j],c[t]@rot@w)
            peer=np.r_[j,ids[j]]
            assert set(peer)==set(np.argsort(abs(D@D[j]))[-6:])
            selected=peer[v[t,peer]]
            assert np.isclose(d['votes'][0,t,j],(z[t,selected]*(D[selected]@a[t])).sum()/max(1,len(selected)))
    goals=np.random.default_rng([889,k,n]).normal(size=(len(c),n))
    gain=(goals*s*state[:,g]).sum(1)*.15/abs(goals).sum(1)
    choice=np.where((goals[:,None]*d['shifts']).sum(2)<0,-1,1)
    assert np.array_equal(d['choice'][:,:5],choice)
    assert np.allclose(d['loss'][768:,5],old['loss'][768:,0])
    assert np.allclose(d['forecast'][768:,5],old['future'][768:,0])
    loss=np.maximum(0,-2*d['choice']*gain[:,None])
    truth=y.reshape(-1,8,n).mean(1)
    error=((d['forecast']-truth[:,None])**2).mean(2)
    for j,(lo,hi) in enumerate(periods):
        assert np.allclose(r['rates'][off//2+j],(g[d['contacts'][lo//32-1:hi//32-1]]==g[None,:,None]).mean())
        for h,score in enumerate([loss,error]):
            idx=off+2*j+h
            assert np.allclose(r['cost'][idx],score[lo:hi].mean(0))
            for ex in r['data'][idx]:
                t=ex['i']
                assert np.allclose(ex['loss'],loss[t]) and np.allclose(ex['forecast'],d['forecast'][t]) and np.allclose(ex['actual'],truth[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([890,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print('purity',np.mean([r['rates'] for r in rows],0))
for i in range(8):
 print(i,v[:,i].mean(0).round(6),a[i,1:,1].round(6),[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,6)])
