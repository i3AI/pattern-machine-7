from run import *
rows=json.loads((here/'results.json').read_text())
def independent(u,v,a):
    w=np.linalg.lstsq(np.vstack([u-u.mean(0),np.sqrt(len(u)*.01)*np.eye(u.shape[1])]),np.vstack([v-v.mean(0),np.zeros((u.shape[1],v.shape[1]))]),rcond=None)[0]
    return (a-u.mean(0))@w+v.mean(0)
for k,r in enumerate(rows):
    x,y,b,l,t=world(k)
    for z in [l,t]:
        assert np.array_equal(np.prod(z,1),np.repeat([-1,1,-1],128))
    for off,n in [(0,32),(24,96)]:
        d=dict(np.load(here/f'raw{k}_{n}.npz'))
        if k==0:
            g=y.copy();g[128:]=12
            a=lifetime(x[:136],g[:136],n)
            assert np.allclose(a['maps'],d['maps'][:136]) and np.allclose(a['pred'][:,:,0],d['pred'][:136,:,0])
            x2=x.copy();x2[:128-n]=10;g=y.copy();g[:128-n]=2
            a=lifetime(x2[:136],g[:136],n)
            assert np.allclose(a['maps'][128:,0],d['maps'][128:136,0])
        assert np.allclose(d['axes']@d['axes'].transpose(0,2,1),np.eye(12))
        assert np.allclose(np.abs(d['aligned']@d['axes'].transpose(0,2,1)).max(2),1)
        assert np.allclose(.5+(np.concatenate([x[:,-1:],y[:,:-1]],1)[:,None]-.5)@d['maps'],d['pred'])
        for i in [8,128,256,376]:
            q=i//8-1;mu=d['centers'][q];p=d['axes'][q]
            bank=d['raw'][max(i-n,0):i];a=d['raw'][i:i+8,0]
            assert np.allclose(mu,bank.mean((0,1)))
            z=(bank-mu)@p.T
            h=independent(z[:,0],z[:,1],(a-mu)@p.T)
            assert np.allclose(h,d['codes'][i:i+8,1])
            assert np.allclose(h@p+mu,d['maps'][i:i+8,0].reshape(8,144))
            for model,key in [(1,'axes'),(2,'aligned')]:
                c=np.stack([(d['raw'][j]-d['centers'][j//8])@d[key][j//8].T for j in range(max(i-n,0),i)])
                frame_now=d[key][q]
                r0=independent(c[:,0],c[:,1],(a-mu)@frame_now.T)
                assert np.allclose(r0@frame_now+mu,d['maps'][i:i+8,model].reshape(8,144))
        for j in range(24):
            lo,hi=periods[j//4]
            z=d['pred'][lo:hi]-y[lo:hi,None]
            if j%4<2:z=z[:,:,:1]
            if not j%2:z=z@b.T
            e=(z**2).mean((2,3))
            assert np.allclose(e.mean(0),r['cost'][off+j])
            for a,i in zip(r['data'][off+j],[lo,lo+e[:,0].argmax()]):
                assert np.allclose(a['truth'],y[i,0]) and np.allclose(a['pred'],d['pred'][i,:,0]) and np.allclose(a['x'],x[i,-1])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([870,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in [0,4,8,9,12,16,17,20,28,32,33,36,40,41,44]:
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),a[i,:,2].round(6) if i%4==1 else '')
print([[np.where(d[:,i,j]<=0)[0].tolist() for j in range(1,7)] for i in [8,16,32,40]])
