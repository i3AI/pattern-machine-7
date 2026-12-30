from run import *
rows=json.loads((here/'results.json').read_text())
s=np.load(here/'scores.npy')
for k,r in enumerate(rows):
    assert np.array_equal(np.load(here/f'practice{k}.npy'),np.load(here.parent/'747'/f'practice{k}.npy'))
    coef=np.load(here/f'coef{k}.npy');weights=np.array(r['weights'])
    assert np.allclose(weights[:,:,2,0],1) and np.allclose(weights.sum(-1),1)
    assert np.allclose(weights[0,:,[0,3,4,5],2],0)
    assert np.allclose(np.array([s[k,g].mean(0) for g in groups]).reshape(12,6),r['cost'])
    if k<2:
        net,u,m,log,L,bank=start(k);ids,D,x,z,T,X,Y=sample(k,net,u,m,L)
        tx=tests(k)[0];tz=sensors(net,u,m,tx)[0];w,b=bank.fit(np.eye(72))
        assert np.allclose(tz@w+b,np.load(here.parent/'746'/f'pred{k}.npy')[1,:,5])
        mem=Memory(bank,k);X-=mem.mu;z-=mem.mu
        assert np.allclose(D[ids!=0]@L,0)
        assert np.allclose(D[ids==1]@D[ids==2].T,0)
        for i,f in enumerate(ids):
            for j,which in enumerate([np.arange(i),np.arange(i),np.arange(max(i-12,0),i),*([np.flatnonzero(ids[:i]==g) for g in range(3)])]):
                a=coef[which,1,[0,2,4,2,2,2][j]]
                assert np.allclose(mem.g[j],a.T@a)
            for j,n in enumerate([16,128]):
                B,W=mem.predict(X[i,:n],Y[i,:n],f)
                assert np.allclose(B,coef[i,j]) and np.allclose(W,weights[i,j])
                if i%6==0:
                    R=X[i,:n];y=Y[i,:n]
                    for idx in [0,1,2,3,4,5]:
                        kernels=[mem.base,mem.old]
                        if idx==2:kernels=kernels[:1]
                        if W[idx,2]>0:
                            a=mem.g[{0:0,3:1,4:2,5:3+f}[idx]]
                            kernels.append(a/np.trace(mem.C@a))
                        est=[];P=[]
                        for K in kernels:
                            d,V=np.linalg.eigh(K);Z=V*np.sqrt(np.maximum(d,0))
                            M=R@Z;G=np.eye(72)+2*M.T@M;b=2*M.T@y
                            t=np.linalg.solve(G,b);est.append(Z@t)
                            P.append(.5*(b@t)-np.log(np.linalg.cholesky(G).diagonal()).sum())
                        ww=np.exp(P-np.max(P));ww/=ww.sum()
                        assert np.allclose(ww@np.stack(est),B[idx])
            mem.store(coef[i,1],f)
        for i in range(72):
            out=z@coef[i].transpose(0,2,1)
            y=T[:,i,None];reg=abs(y)*(np.signbit(y)!=np.signbit(out))
            assert np.allclose(s[k,i,:,0],reg.mean(1)) and np.allclose(s[k,i,:,1],((out-y)**2).mean(1))
    for l,pair in enumerate(r['data']):
        for ex in pair:
            i=ex['i'];assert i in groups[l//2]
            assert np.allclose(coef[i,l%2]@ex['z'],ex['pred'])
            if k<2:assert np.isclose(T[ex['j'],i],ex['true']) and np.array_equal(x[ex['j']],ex['x'])
a=np.array(json.loads((here/'estimates.json').read_text()))
v=np.array([r['cost'] for r in rows])
idx=np.random.default_rng([748,1]).integers(0,12,(50000,12))
d=v-v[:,:,:1]
assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
print(v.mean(0)[::2].round(6))
for i in [0,4,8]:
 print(i,a[i,:,1:4].round(6))
 for j in range(1,6):print(j,np.flatnonzero(d[:,i,j]<=0))
x=d[:,[0,4],3].mean(1)
print(x.mean(),np.quantile(x[idx].mean(1),[.025,.975]))

