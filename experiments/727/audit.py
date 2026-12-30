from run import *
from pm7.integrated.r727.unit import mix
rows=json.loads((here/'results.json').read_text());scores=np.load(here/'scores.npy')
def check(g,w):
    z=(g+.01*np.eye(len(g)))@w
    assert np.isclose(w.sum(),1) and w.min()>-1e-9 and z.min()>=z@w-1e-7
for k,row in enumerate(rows):
    assert np.allclose(scores[k].mean(1),row['cost'])
    assert np.array_equal(scores[k,:4],scores[k,12:16])
    for mode in range(2):
        n=mode*12
        assert np.array_equal(scores[k,n:n+4],scores[k,n+8:n+12])
        r,b,maps,w,h,menus=world(k)
        u=[b[:,:4],b[:,4:8],b[:,4+mode*4:8+mode*4]]
        models=[]
        for i,count in enumerate([256,256,64]):
            a=Unit(w[i],h[i],models);models.append(a)
            G=np.zeros_like(a.err)
            for t in range(count):
                x,noise,perm=draw(r);y=feat(x,u[i])@maps[i]+noise
                if k==0 or i==2:
                    diff=np.stack([(f@np.linalg.solve(m.g+.01*np.eye(len(m.g)),m.b)-y).sum(1)/4 for f,m in zip(a.features(x),a.fits)])
                    for j,z in enumerate([diff[:1+i],diff[[0]+list(range(1+i,1+2*i))]]):
                        G[j]+=np.einsum('abc,dbc->ad',z,z)
                a.learn(x,y[np.arange(16)[:,None],perm])
                if k==0 or i==2:assert np.allclose(a.err,G)
                if t!=count-1 and not(i==2 and t==3):continue
                s=n+2*(i+int(i==2 and t==63))
                xx,g=menus[i];truth=feat(xx,u[i])@maps[i];p,f,o=a.issue(xx)
                check(a.err[0],f);check(a.err[1],o)
                if i:check(a.err[0,1:,1:],mix(a.err[0,1:,1:]))
                assert np.allclose(p[:,0],sum(f[j]*p[:,[1,5,6][j]] for j in range(i+1)))
                pick=np.einsum('nmij,nj->nmi',p,g).argmax(2)
                val=np.einsum('nij,nj->ni',truth,g)
                reg=val.max(1)[:,None]-val[np.arange(512)[:,None],pick]
                assert np.allclose(scores[k,s:s+2],[reg,((p-truth[:,None])**2).mean((2,3))])
                for e in row['data'][s//2]:
                    j=e['t']
                    for key,v in dict(x=xx,g=g,y=truth,p=p,pick=pick,loss=reg).items():assert np.allclose(e[key],v[j])
                    assert np.allclose(e['weights'],f)
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([727,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(5))
for i in (4,6,16,18):
    print(i,a[i,:,1:3].round(5),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in (1,3,5)])
    print(np.mean([r['data'][i//2][0]['weights'] for r in rows],0))
z=np.array([r['data'][3][0]['weights'][2]-r['data'][9][0]['weights'][2] for r in rows])
print(np.quantile(z[idx].mean(1),[.025,.975]))
