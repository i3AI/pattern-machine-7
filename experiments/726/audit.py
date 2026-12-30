from run import *
from pm7.integrated.r726.unit import gradients,bias,pool
rows=json.loads((here/'results.json').read_text())
scores=np.load(here/'scores.npy')
for k,row in enumerate(rows):
    assert np.allclose(row['cost'],scores[k].mean(1))
    assert np.array_equal(scores[k,:2],scores[k,8:10])
    for mode in range(2):
        r,b,maps,w,h,menus=world(k);u=[b[:,:4],b[:,mode*4:mode*4+4]]
        models=[Model(j,w,h) for j in range(8)]
        for t in range(288):
            i=int(t>=256)
            x,noise,perm=draw(r);z=feat(x,u[i]);y=z@maps[i]+noise
            shuffled=y[np.arange(16)[:,None],perm]
            assert np.allclose(y.sum(1),shuffled.sum(1))
            if t==0:
                for paired in [False,True]:
                    dw,dh=gradients(x,y,w,h[0],paired)
                    if not paired:
                        for aa,bb in zip((dw,dh),gradients(x,shuffled,w,h[0],False)):assert np.allclose(aa,bb)
                    def loss(step):
                        p=bias(np.maximum(bias(x)@(w+step*dw),0))@(h[0]+step*dh)
                        e=p-y
                        if not paired:e=e.sum(1)/4
                        return (e**2).sum(-1).mean()/2
                    assert np.isclose((loss(1e-8)-loss(-1e-8))/2e-8,(dw*dw).sum()+(dh*dh).sum(),rtol=1e-5)
            for j,a in enumerate(models):a.learn(i,z if j==6 else x,y if j==5 else shuffled)
            if t==255:
                assert np.array_equal(models[0].encoder(0).w,models[7].encoder(0).w)
                old=models[0].encoder(0).w.copy()
            if t not in [255,259,287]:continue
            assert np.array_equal(old,models[7].encoder(0).w) and np.array_equal(models[2].encoder(0).w,w)
            for l in ([1,0] if t==287 else [i]):
                n=4*mode+({255:0,259:1,287:2}[t])+int(t==287 and l==0)
                xx,g=menus[l];zz=feat(xx,u[l]);truth=zz@maps[l]
                p=np.stack([a.issue(l,zz if j==6 else xx)[0] for j,a in enumerate(models)],1)
                pick=np.einsum('nmij,nj->nmi',p,g).argmax(2)
                val=np.einsum('nij,nj->ni',truth,g)
                reg=val.max(1)[:,None]-val[np.arange(512)[:,None],pick]
                assert np.allclose(scores[k,2*n:2*n+2],[reg,((p-truth[:,None])**2).mean((2,3))])
                for e in row['data'][n]:
                    j=e['t']
                    for key,v in dict(x=xx,g=g,y=truth,p=p,pick=pick,loss=reg).items():assert np.allclose(e[key],v[j])
                    for f,a in enumerate(models):assert np.allclose(e['code'][f],a.code(l,zz[j] if f==6 else xx[j]))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([726,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5))
for i in (0,2,4,10,12):
    print(i,a[i,:,1].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,2,3,4,7)])
for z in [d[:,2,1]-d[:,10,1],v[:,6,0]-v[:,0,0],v[:,14,0]-v[:,8,0]]:print(np.quantile(z[idx].mean(1),[.025,.975]))
