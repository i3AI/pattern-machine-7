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
    x,y,t,s,q,T,changed=world(k,g,rules)
    P,D,B,A=[np.load(here/f'{name}{k}.npy') for name in ['out','maps','dirs','means']]
    assert changed.sum()==2 and (s!=t).all() and not P[:128].any()
    assert (D.sum(2)<=3).all() and not D[:,3:5].any()
    assert np.allclose(B[15:,2],B[15,2]) and np.allclose(B[:,5],B[0,5])
    assert np.allclose(B[:,0],B[:,1]) and np.allclose(A[:,0],A[:,4])
    n=np.arange(len(t))
    xx=np.concatenate([x[:,0],x[n,1,s,None]],1)
    yy=np.concatenate([y[:,0],y[n,1,s,None]],1)
    z=np.einsum('tnhri,tnhrj->tnhij',xx.reshape(-1,5,2,2,4),yy.reshape(-1,5,2,2,4)).reshape(-1,5,2,16)/2
    for m,i in enumerate(range(128,len(t),128)):
        h=slice(max(0,i-2048),i);v=z[h];l=s[h];message=np.empty((len(v),5))
        for j in range(8):
            mask=l==j-4 if j>=4 else np.ones(len(v),bool)
            f=v[mask,min(j,4)]
            a,c=(f-f.mean(0)).transpose(1,0,2);C=a.T@c
            d=B[m,0,j];assert np.allclose(d@(C+C.T)@d,np.linalg.eigvalsh(C+C.T)[-1])
            val=f.mean(1)@d
            message[mask,min(j,4)]=(val-val.mean())/val.std()
        w=4*message[:,4:5]*(l[:,None]==np.arange(4))
        U=np.einsum('ni,nj->nij',message[:,:4],w).reshape(-1,2,4,16).mean(2)
        assert np.allclose(A[m,0],U.mean((0,1)).reshape(4,4))
        gain=np.prod(U-U.mean(0),1).mean(0)
        assert np.allclose(gain[D[m,0]].sum(),np.maximum(np.sort(gain)[-3:],0).sum())
    reg=T[:,:,0].max(1)[:,None]-T[n[:,None],P[:,:,:,0].argmax(2),0]
    err=np.square(P-T[:,None]).mean((2,3))
    idx=0
    for a,c in [(2048,4096),(4096,5120),(6144,8192)]:
        for flag in [True,False]:
            mask=(n>=a)&(n<c)&(changed[t]==flag)
            for H in [reg,err]:
                assert np.allclose(H[mask].mean(0),r['cost'][idx])
                z=np.flatnonzero(mask)
                for ex,j in zip(r['data'][idx],[z[0],z[H[mask][:,0].argmax()]]):
                    assert ex['i']==j and np.array_equal(ex['pred'],P[j]) and np.array_equal(ex['truth'],T[j])
                idx+=1
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12)))
    a=np.array(json.loads((here/'estimates.json').read_text()))
    v=np.array([r['cost'] for r in rows])
    idx=np.random.default_rng([812,1]).integers(0,12,(50000,12))
    d=v-v[:,:,:1]
    assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
    for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    assert np.array_equal(v,np.load(here/'scores.npy'))
    print(v.mean(0).round(5))
    for m in [0,1]:
        d=v-v[:,:,m:m+1]
        for i in range(8,12):
            print(m,i,np.quantile(d[:,i][idx].mean(1),[.025,.975],0).round(4),[np.flatnonzero(d[:,i,j]<=0).tolist() for j in ([2,5] if i<10 else [3,4])])
        print('retention',np.quantile((v[:,10:12,m]-v[:,2:4,m])[idx].mean(1),[.025,.975],0))
