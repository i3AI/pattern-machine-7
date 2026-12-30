from run import *
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    x,o,q=sample(k);d=dict(np.load(here/f'raw{k}.npz'))
    free=np.zeros_like(x,dtype=bool)
    ix=np.arange(len(x))
    free[ix[:,None],q[:,:3]]=True
    assert np.all((q[:,None,3:6]==d['pick'][:,:,None]).any(2))
    if k==0:
        visible=free.copy()
        visible[ix[:,None],d['pick']]=True
        alt=online(np.where(visible,x,-222.)[:2048],q[:2048])
        for key,v in alt.items():assert np.array_equal(v,d[key][:2048])
    for j in range(5):
        visible=free.copy();visible[ix,d['pick'][:,j]]=True
        assert (visible.sum(1)==4).all()
        assert not visible[ix[:,None],q[:,6:]].any()
        p=d['prior'][:,j];u=d['post'][:,j]
        assert np.allclose(u[visible],x[visible])
        state=u if j<2 else np.where(visible,x,p)
        a=np.vstack([np.full(12,.5),state[:-1]])
        for t in [32,1100,8192,24576,32769,49152,73727]:
            hi=t//32*32;lo=max(0,hi-1024)
            b=free[lo:hi].astype(float);e=b*(x[lo:hi]-p[lo:hi])
            c=(e.T@e)/(16+b.T@b)
            var=np.diag(c)+.005
            choices=q[t,3:6];score=(c[choices][:,q[t,6:]]**2).mean(1)/var[choices]
            assert d['pick'][t,j]==choices[0 if j in [1,3] else score.argmax()]
            assert np.allclose(np.clip(p[t]+((x[t]-p[t])*visible[t]/var)@c,0,1)[~visible[t]],u[t,~visible[t]])
            if j==4:
                assert np.allclose(p[t],p[t-1]+.1*visible[t-1]*(x[t-1]-p[t-1]))
            else:
                for col in [0,5,11]:
                    mask=visible[lo:hi,col]
                    z=a[lo:hi][mask];y=x[lo:hi,col][mask]
                    assert len(y)
                    w=np.linalg.lstsq(np.vstack([z-z.mean(0),np.eye(12)*np.sqrt(len(y)*.01)]),np.r_[y-y.mean(),np.zeros(12)],rcond=None)[0]
                    assert np.allclose(p[t,col],np.clip((a[t]-z.mean(0))@w+y.mean(),0,1))
    for j in range(18):
        visits=[0] if j%6>=4 else [1,2]
        key='prior' if j%2 else 'post'
        for u,v in enumerate(visits):
            t=24576*v+o.argsort()[j//6]*8192+np.arange(512 if j%6 in [2,3] else 8192)
            e=d[key][t]-x[t,None]
            z=np.take_along_axis(e,q[t,None,6:],2)
            assert np.allclose((z*z).mean((0,2)),r['separate'][j][u])
        assert np.allclose(np.mean(r['separate'][j],0),r['cost'][j])
        for a in r['data'][j]:
            i=a['i']
            assert np.allclose(a['pred'],d[key][i][:,q[i,6:]]) and np.allclose(a['truth'],x[i,q[i,6:]])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([875,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
assert np.allclose(v,np.load(here/'scores.npy'))
for i in range(18):
 print(i,v[:,i].mean(0).round(6),a[i,:,1].round(6),a[i,:,2].round(6) if i%6==3 else '')
 if i%6==0:print('bare savings lower',np.quantile((v[:,i,[3,4]]-v[:,i,2,None])[idx].mean(1),.025,0),[np.where(d[:,i,j]<=0)[0] for j in [1,4]],np.where(d[:,i+1,2]<=0)[0])
