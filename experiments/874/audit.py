from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    inputs,o=sample(k)
    y,p,x,m,u,h,order=inputs
    q,t=order[:,:6],order[:,6:]
    assert (np.sort(order,1)==np.arange(12)).all()
    d=dict(np.load(here/f'raw{k}.npz'))
    assert np.array_equal(d['truth'],np.take_along_axis(y,t,1))
    if k==0:
        z=y.copy();z[1234:]=5
        a=study(z,*inputs[1:])
        assert np.array_equal(a['pick'][:1235],d['pick'][:1235])
        z[1234,q[1234]]=y[1234,q[1234]]
        a=study(z,*inputs[1:])
        assert np.allclose(a['pred'][:1235],d['pred'][:1235])
    for i in [0,32,71,530,8159,8192,16384,24575]:
        end=i//32*32;start=max(0,end-256)
        for j,idx in enumerate(d['pick'][i]):
            a=x if j==6 else m if j==7 else p
            e=y[start:end]-a[start:end];g=e.T@e/max(len(e),1)
            assert idx==-1 if j==5 else 0<=idx<6
            v=a[i,t[i]]
            if j!=5:
                s=q[i,idx]
                v=np.clip(v+g[s,t[i]]*(y[i,s]-a[i,s])/(.005+g[s,s]),0,1)
            assert np.allclose(v,d['pred'][i,j])
            if j==1:
                b=np.array([(g[s,t[i]]**2).mean()/(g[s,s]+.005) for s in q[i]])
                assert np.allclose(b,d['g'][i]) and b.argmax()==idx
    for j in range(6):
        start=o.argsort()[j//2]*8192;end=start+(8192 if j%2 else 512)
        e=(d['pred'][start:end]-d['truth'][start:end,None])**2
        assert np.allclose(r['cost'][j],e.mean((0,2)))
        for a,i in zip(r['data'][j],[start,start+e[:,0].mean(1).argmax()]):
            assert np.allclose(a['pred'],d['pred'][i]) and np.allclose(a['obs'],y[i,q[i]]) and np.array_equal(a['pick'],d['pick'][i])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([874,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(6):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6))
 print('influence lower',np.quantile((v[:,i,[4,5,8,9]]-v[:,i,1,None])[idx].mean(1),.025,0).round(6),np.where(v[:,i,1]>=v[:,i,4])[0],np.where(v[:,i,0]>=v[:,i,1])[0])
