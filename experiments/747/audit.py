from run import *
from pm7.integrated.r746.unit import Bank
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    net,u,m,log,L,bank=start(k)
    assert np.array_equal(log,np.load(here/f'practice{k}.npy')) and np.array_equal(log,np.load(here.parent/'746'/f'practice{k}.npy'))
    tx=tests(k)[0];tz=sensors(net,u,m,tx)[0];w,b=bank.fit(np.eye(72))
    assert np.allclose(tz@w+b,np.load(here.parent/'746'/f'pred{k}.npy')[1,:,5])
    x,z,D,Y,T=sample(k,net,u,m,L)
    assert np.allclose(D[:,32:].T@L,0) and np.allclose(np.linalg.norm(D,axis=0),1)
    assert np.allclose(L@np.linalg.pinv(L)@D[:,:32],D[:,:32])
    X=inputs(z,maps(bank,k));pr=np.load(here/f'pred{k}.npy')
    for t,n in enumerate([8,32,256]):
        y=Y[:n]
        P=[];e=[]
        for V in X:
            K=V[:n]@V[:n].T+.5*np.eye(n)
            b=np.linalg.solve(K,y)
            P.append(V[256:]@V[:n].T@b)
            e.append(-.5*(2*np.log(np.linalg.cholesky(K).diagonal()).sum()+(y*b).sum(0)))
        w=np.exp(e[0]-np.logaddexp(e[0],e[1]))
        assert np.allclose(w,r['probs'][t])
        p=np.stack([w*P[0]+(1-w)*P[1],P[0],P[1],(P[0]+P[1])/2,P[2],P[3]],-1)
        assert np.allclose(p,pr[t])
        for f in range(2):
            sl=slice(f*32,f*32+32);v=T[:,sl,None];a=p[:,sl]
            reg=np.maximum(v,0)-np.where(a>0,v,0)
            assert np.allclose(reg.mean(1),s[k,t*4+2*f])
            assert np.allclose(((v-a)**2).mean(1),s[k,t*4+2*f+1])
            for o in r['data'][2*t+f]:
                j=o['j'];c=o['c']
                assert np.allclose(o['x'],x[256+j]) and np.allclose(o['y'],Y[:n,c])
                assert np.allclose(o['pred'],p[j,c]) and np.isclose(o['true'],T[j,c])
            assert np.isclose(reg[:,:,0].max(),abs(o['true']))
    assert np.allclose(r['cost'],s[k].mean(1))
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([747,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
w=np.array([r['probs'] for r in rows]).reshape(12,3,2,32).mean(3)
print(v.mean(0)[::2].round(5),w.mean(0).round(4))
for x in [w[:,1,:1]-w[:,1,1:],d[:,4],d[:,10],d[:,::2].mean(1)]:
 print(x.mean(0).round(5),np.quantile(x[idx].mean(1),[.025,.975],axis=0).round(5))
for i,j in [(4,2),(4,5),(10,1),(10,2)]:print(i,j,np.flatnonzero(d[:,i,j]<=0))

