from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,m,p=sample863(k)
    assert (m.sum(4)==6).all()
    for j in range(3):
        assert np.array_equal(x[j,:,1][:,:,p[j].argsort()],x[j,:,0])
        for s in [0,1]:
            d=dict(np.load(here/f'raw{k}_{j}_{s}.npz'))
            o=[s,1-s];f=d['f'];y=flatten(x[j])[:,o];v=flatten(m[j])[:,o]
            assert np.array_equal(f[v],y[v])
            for z in range(2):
                c=f[:,z]-d['mu'][z];b=d['basis'][0,z]
                assert np.allclose(b.T@(c[:2048].T@c[:2048]/2048+.01*np.eye(12))@b,np.eye(4))
                assert np.allclose(c@b,d['code'][:,z,0])
            if k==0:
                g=f.copy();g[6144:,0]=55
                h=np.where(v,y,43);h[6144:]=42
                alt=study(g,h,v,p[j] if not s else p[j].argsort(),[863,k,j,s])
                assert np.allclose(alt['pred'][:,:,:7],d['pred'][:,:,:7])
            for l,lag in enumerate([1,4]):
                tr=np.arange(2049,6140);ix=np.arange(6145,8188)
                for i in range(8):
                    t=f if i==6 else d['code'][:,:,i if i<5 else 0]
                    q=np.concatenate([t[:-1],t[1:]],axis=-1)
                    w=d['weights'][l,i,:,:q.shape[-1]+1]
                    if k==0:
                        a=q[tr-1,int(i==6)]
                        a=np.c_[(a-a.mean(0))/a.std(0),np.ones(len(a))]
                        ind=tr+(0 if i==5 else lag)
                        for col in [0,11]:
                            mask=v[ind,0,col];n=a.shape[1]
                            b=np.linalg.lstsq(np.vstack([a[mask],np.eye(n)*np.sqrt(.01*mask.sum())]),np.r_[y[ind,0,col][mask]-.5,np.zeros(n)],rcond=None)[0]
                            assert np.allclose(a@b,q[tr-1,int(i==6)]@w[col,:-1]+w[col,-1])
                    assert np.allclose(np.clip(q[ix-1,int(i!=7)]@w[:,:-1].T+w[:,-1]+.5,0,1),d['pred'][l,:,i])
                assert np.allclose(d['pred'][l,:,8],np.average(y[tr+lag,0],0,weights=v[tr+lag,0]))
                e=((d['pred'][l]-y[ix+lag,0,None])**2).mean(-1)
                assert np.allclose(e.mean(0),r['direction'][j][s][l])
                for b,t in enumerate([0,e[:,0].argmax()]):
                    a=r['data'][2*j+l][s*2+b];i=ix[t]
                    for key,value in dict(x=np.where(v,y,-1)[i-1:i+1],f=f[i-1:i+1],code=d['code'][i-1:i+1],truth=y[i+lag,0],pred=d['pred'][l,t]).items():assert np.allclose(a[key],value)
    assert np.allclose(np.mean(r['direction'],1).reshape(6,9),r['cost'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([863,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
print(v.mean(0).round(6));print(a[:,:,1].round(6));print(a[:,:,3].astype(int));print([np.where(x<=0)[0].tolist() for x in d[:,:,1].T])
print(np.array([r['direction'] for r in rows]).mean(0)[:,:,:,:2].round(5))
