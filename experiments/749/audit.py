from run import *
from concurrent.futures import ProcessPoolExecutor
def check(k):
    row=json.loads((here/'results.json').read_text())[k]
    initial,B,U,ids,X,Y,F,x,z,T,r,idx=archive(k)
    assert np.allclose(B,np.load(here.parent/'748'/f'coef{k}.npy')[idx,1,2])
    assert len(np.unique(np.r_[U,z,X.reshape(-1,72)],axis=0))==len(U)+len(z)+72*16
    R=responses(B@U.T);g,c,d=group(R,k);shuffle=r.permutation(g)
    assert np.array_equal(g,row['tag']) and len(set(g))==max(1,sum(d>c))
    assert np.array_equal(shuffle,row['shuffled'])
    assert np.allclose(row['purity'],[purity(x,ids) for x in [g,shuffle]])
    co=np.load(here/f'coef{k}.npy')
    for i in range(0,len(F),9):
        q=infer(initial,B,U,R,g,shuffle,(ids+1)%3,X[i],Y[i],(F[i]+2)%3)
        assert np.allclose(co[i,[0,1,2,3,4,7]],np.stack([q[j][0] for j in [0,1,2,3,4,7]]))
        _,O,P,C=initial
        kernels=[P,O]
        for j in np.unique(g):
            K=B[g==j].T@B[g==j];kernels.append(K/np.trace(K@C))
        post=[];ev=[]
        for K in kernels:
            d,V=np.linalg.eigh(K);Z=V*np.sqrt(d.clip(0))
            A=X[i]@Z;G=np.eye(72)+2*A.T@A;b=2*A.T@Y[i]
            w=np.linalg.solve(G,b);post.append(Z@w)
            ev.append(.5*w@b-np.log(np.diag(np.linalg.cholesky(G))).sum())
        w=np.exp(ev-np.max(ev));assert np.allclose(w@post/w.sum(),co[i,0])
    pred=np.stack([z@v.T for v in co]);y=T.T[:,:,None]
    reg=abs(y)*((pred>0)!=(y>0))
    s=np.stack([reg.mean(1),((pred-y)**2).mean(1)],1)
    assert np.allclose(np.load(here/'scores.npy')[k],s)
    assert np.allclose(np.vstack([s[F!=0].mean(0),s[F==0].mean(0)]),row['cost'])
    for l,pair in enumerate(row['data']):
        for o in pair:
            i=o['i'];j=o['j']
            assert np.allclose(pred[i,j],o['pred']) and np.array_equal(x[j],o['x'])
            assert np.isclose(o['true'],T[j,i]) and np.array_equal(Y[i],o['y'])
        assert np.isclose(reg[i,j,0],reg[(F==0)==bool(l),:,0].max())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12)))
    rows=json.loads((here/'results.json').read_text())
    a=np.array(json.loads((here/'estimates.json').read_text()))
    v=np.array([r['cost'] for r in rows])
    idx=np.random.default_rng([749,1]).integers(0,12,(50000,12))
    d=v-v[:,:,:1]
    assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
    for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    print(v.mean(0).round(6),a[0,:,1:4].round(6),a[2,1,1:3])
    print([len(set(r['tag'])) for r in rows],np.mean([r['purity'] for r in rows],0))
    for j in range(1,8):print(j,np.flatnonzero(d[:,0,j]<=0))

