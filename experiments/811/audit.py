from run import *
rows=json.loads((here/'results.json').read_text())
def check(k):
    r=rows[k]
    X,Y,train,g,rules=stream(k,4)
    u=Unit(4,np.random.default_rng([806,k,4,1]))
    old=np.load(here.parent/f'806/out{k}_4.npy')
    idx=0
    for m in (1,2):
        for x,y in train(m):u.observe(x,y)
        for s,t in ([(0,0)] if m==1 else [(0,0),(0,1),(1,0)]):
            assert np.array_equal(u.predict(s,t,X[:,s,0],Y[:,s,0],X[:,t,1]),old[idx]);idx+=1
    b=Bridge(u,np.random.default_rng([807,k,1]))
    x,y,t,s,q,T,kind,B=world(k,g,rules)
    assert (s!=t).all() and (B[:192].sum(1)%2==0).all() and (B[192:].sum(1)%2==1).all()
    assert len(np.unique(B[192:],axis=0))==32
    P,D,A,R=[np.load(here/f'{name}{k}.npy') for name in ['out','maps','mean','score']]
    counts=(np.linalg.norm(D,axis=(3,4))>.5).sum(2)
    assert np.array_equal(counts,r['counts']) and (counts.sum(0)<=[8,8,4,64,8,0]).all()
    assert np.array_equal((np.linalg.norm(D[:,0],axis=(2,3))>.5),allocate(R))
    v=b.message(0,x[:,:,0],y[:,:,0]);w=b.message(1,x[:,:,1],y[:,:,1])
    for h in range(4):
        W=w[:6144,h]*(np.arange(4)==s[:6144,h,None])*4
        z=(v[:6144,h].reshape(-1,4,4).transpose(0,2,1)@W.reshape(-1,4,4)/4).reshape(-1,2,16)
        assert np.allclose(z[:512].mean((0,1)),A[h].flatten())
        u=z[:512]-z[:512].mean(0)
        cross=u[:,0].T@u[:,1]
        d=D[h,3].reshape(16,16)
        assert np.allclose(np.diag(d@(cross+cross.T)@d.T),np.linalg.eigvalsh(cross+cross.T)[::-1])
        assert np.allclose(R[h],np.prod((z[512:]-A[h].flatten())@d.T,axis=1).mean(0))
    labels=kind[np.arange(4),t[6144:]]
    T=T[6144:];choices=P[...,0].argmax(3)
    reg=T[...,0].max(2)[:,:,None]-T[np.arange(2048)[:,None,None],np.arange(4)[:,None],choices,0]
    err=((P-T[:,:,None])**2).mean((3,4))
    for m,mask in enumerate([labels==1,labels==0,labels==2,labels>=0]):
        for h,H in enumerate([reg,err]):
            idx=2*m+h
            assert np.allclose(H[mask].mean(0),r['cost'][idx])
            z=np.flatnonzero(mask)
            for ex,j in zip(r['data'][idx],[z[0],z[H[mask][:,0].argmax()]]):
                i,l=divmod(j,4)
                assert ex['i']==i+6144 and np.array_equal(ex['pred'],P[i,l]) and np.array_equal(ex['truth'],T[i,l])
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12)))
    a=np.array(json.loads((here/'estimates.json').read_text()))
    v=np.array([r['cost'] for r in rows])
    idx=np.random.default_rng([811,1]).integers(0,12,(50000,12))
    d=v-v[:,:,:1]
    assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
    for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    assert np.array_equal(v,np.load(here/'scores.npy'))
    print(v.mean(0).round(5))
    print(a[:4,:,1:3].round(5))
    print(a[6:,:,1:3].round(5))
    for i in [0,1]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
    print('rank distribution',np.stack([np.array(r['counts'])[np.argsort(r['sizes'])] for r in rows]).mean(0))
