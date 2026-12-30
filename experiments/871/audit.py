from run import *
import importlib.util
spec=importlib.util.spec_from_file_location('previous',here.parent/'870/run.py')
oldrun=importlib.util.module_from_spec(spec);spec.loader.exec_module(oldrun)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    second,raw,x,y,p,mods=source(k)
    u,v,f,l,t=oldrun.world(k)
    assert np.array_equal(f,p)
    assert np.array_equal(mods[2:].sum(1),np.zeros(6))
    for off,n in [(0,32),(12,96)]:
        d=dict(np.load(here/f'raw{k}_{n}.npz'))
        with np.load(here.parent/f'870/raw{k}_{n}.npz') as old:
            b=old['aligned'][-1];m=old['centers'][-1]
            train=np.concatenate([old['raw'][-128:],second])
            assert np.allclose(train[:128],measure(u[-128:],v[-128:]))
        if k==0:
            g=raw.copy();g[:,12:,1]=999
            assert np.allclose(study(train,g,x,b,m)['pred'][:,:13],d['pred'][:,:13])
        assert np.allclose(d['a'],(train-m)@b.T)
        assert np.allclose(d['code'],(raw-m)@b.T)
        for z,w in zip(np.split(d['a'],8),d['mem']):
            a=z[:,0]-z[:,0].mean(0);c=z[:,1]-z[:,1].mean(0)
            q=np.linalg.lstsq(np.vstack([a,np.sqrt(.32)*np.eye(12)]),np.vstack([c,np.zeros((12,12))]),rcond=None)[0]
            assert np.allclose(w[:-1],q)
        for i in range(8):
            h=np.concatenate([d['a'][-8:],d['code'][i]])
            for j in range(32):
                e=np.c_[h[j:j+8,0],np.ones(8)]@d['mem']-h[j:j+8,1]
                ix=(e**2).sum(1).argmin(0)
                assert np.array_equal(ix,d['choice'][i,j])
                pred=np.r_[h[j+8,0],1]@d['mem']
                assert np.allclose(pred[ix,np.arange(12)],d['codes'][i,j,0])
            assert np.allclose(.5+np.einsum('ti,tmij->tmj',x[i]-.5,(d['codes'][i]@b+m).reshape(32,7,12,12)),d['pred'][i,:,:7])
        for j in range(12):
            ix=[slice(2,8),slice(0,1),slice(1,2)][j//4]
            h=slice(8,32) if j%4<2 else slice(0,8)
            e=d['pred'][ix,h]-y[ix,h,None]
            if j%2==0:e=e@p.T
            assert np.allclose(r['cost'][off+j],(e**2).mean((0,1,3)))
            for a in r['data'][off+j]:
                i=a['i'];s=a['t']
                assert np.allclose(a['pred'],d['pred'][i,s]) and np.allclose(a['truth'],y[i,s]) and np.allclose(a['x'],x[i,s])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([871,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in [0,1,2,4,6,8,12,13,14,16,18,20]:
 print(i,v[:,i].mean(0).round(5),a[i,:,1].round(5))
print([[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,7)] for i in [0,4,12,16]])
