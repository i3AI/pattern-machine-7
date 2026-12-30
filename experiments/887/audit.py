from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
 for off,n in [(0,36),(12,72)]:
    x,g,s,c,state,m,p=source(k,n)
    d=dict(np.load(here/f'raw{k}_{n}.npz'))
    b=d['base'][::8];e=np.where(m[::8],x[::8]-b,0)
    assert np.all(np.bincount(g)==6)
    if k==0:
        u=infer(np.where(m,x,-50.),m,d['base'],g,s,c)
        assert np.allclose(u['pred'],d['pred'])
        alt=x.copy();alt[8193:]=900
        assert np.allclose(infer(alt,m,d['base'],g,s,c)['pred'][:1025],d['pred'][:1025])
    for t in [512,1280,1504]:
        h=slice(t-256,t)
        eff=c[h].T@e[h]
        axis=abs(eff).argmax(0);pol=np.sign(eff[axis,np.arange(n)])
        assert np.array_equal(axis,d['groups'][t//32])
        for i in np.where(~m[t*8])[0][:2]:
            ids=np.where((axis==axis[i])&m[t*8])[0]
            assert np.isclose(d['msg'][t,0,i],pol[i]*np.sum(pol[ids]*e[t,ids])/max(1,len(ids)))
            for j in range(4):
                a=np.c_[c[h],d['msg'][h,j,i]]
                y=x.reshape(-1,8,n)[h,1:,i];v=m.reshape(-1,8,n)[h,1:,i]
                ok=v.any(1);y=((y*v).sum(1)/v.sum(1).clip(1)-b[h,i])[ok]
                u=a[ok]-a[ok].mean(0)
                w=np.linalg.lstsq(np.vstack([u,np.eye(u.shape[1])*np.sqrt(.01*len(y))]),np.r_[y-y.mean(),np.zeros(u.shape[1])],rcond=None)[0]
                pred=b[t,i]+y.mean()+(np.r_[c[t],d['msg'][t,j,i]]-a[ok].mean(0))@w
                assert np.isclose(np.clip(pred,0,1),d['pred'][t,j,1,i])
    for j in range(12):
        lo,hi=periods[j//6];l=j%2
        cols=np.where((p[j//6]//12)%3==j%6//2)[0]
        v=d['pred'][lo:hi,:,l][:,:,cols]
        y=x.reshape(-1,8,n)[lo:hi][:,:,cols]
        y=y[:,1:].mean(1) if l else y[:,0]
        sc=~m[lo*8:hi*8:8,cols]
        assert np.allclose(r['cost'][off+j],((v-y[:,None])**2).transpose(0,2,1)[sc].mean(0))
        for a in r['data'][off+j]:
            t=a['i']-lo
            assert np.allclose(a['truth'],y[t]) and np.allclose(a['pred'],v[t]) and np.array_equal(a['sel'],sc[t])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([887,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print('recovery',np.mean([r['rates'] for r in rows],0))
for i in [0,6,12,18]:
 z=v[:,i:i+6].reshape(12,3,2,5)
 diff=z[:,:,:,3:4]-z[:,:,:,:3]
 b=z[:,:,1].mean(1)
 print(i,b.mean(0).round(6),'harm',np.argwhere(np.quantile(diff[idx].mean(1),.975,0)<0))
 print('vs direct,base,passive',np.quantile((b[:,[3,4,1]]-b[:,:1])[idx].mean(1),[.025,.975],0).round(6),'fail',np.where(b[:,0]>=b[:,3])[0])
 print('others vs direct',np.quantile((b[:,3:4]-b[:,1:3])[idx].mean(1),[.025,.975],0).round(6))
