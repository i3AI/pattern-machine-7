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
    P,L,F,E=[np.load(here/f'{name}{k}.npy') for name in ['out','log','flags','e']]
    seq=extra(k,g,rules)
    W=np.load(here/f'weights{k}.npy')
    x,y,sw=map(np.stack,zip(*seq));assert np.array_equal(sw,F)
    t,s=L.T;assert (s!=t).all()
    j=np.arange(len(t));T=y[j,1,1,t];q=x[j,1,1,t]
    v=b.message(0,x[:,0,0],y[:,0,0])
    w=b.message(1,x[:,1,0],y[:,1,0])
    sparse=w*(s[:,None]==np.arange(4))*4
    assert not W[0].any()
    for raw,models in [(sparse,range(5)),(w,[5])]:
        blocks=(v.reshape(-1,2,4,4).transpose(0,1,3,2)@raw.reshape(-1,2,4,4)/4).reshape(-1,2,16)
        for i in range(1,128):
            u=blocks[:i*8];h=u-u.mean(0)
            D=h[:,0].T@h[:,1]
            for m in models:
                M=h[:,0].T@h[:,0] if m==3 else D
                vec=np.linalg.eigh(M+M.T)[1][:,-1]
                assert abs(vec@W[i,1,m].flatten())>.99999
                assert np.allclose(W[i,0,m].flatten(),u.mean((0,1)))
    for m in range(6):
        U=W[j//64,:,m]
        A=(b.mean[1]+((v[:,None,:]@U[:,0])[:,0]*b.std[1])[:,:,None]*b.basis[1]).reshape(-1,4,4,4)
        D=(((v[:,None,:]@U[:,1])[:,0]*b.std[1])[:,:,None]*b.basis[1]).reshape(-1,4,4,4)
        def update(h,X,Y,z):
            d=X@D[j,(z+int(m==4))%4]
            return (h+(d*(Y-X@A[j,z])).sum((1,2)))/(1+(d*d).sum((1,2)))
        old=np.r_[0,E[:-1,6+m]]*.9 if m not in (1,2) else np.zeros(len(t))
        h=update(old,x[j,1,0,s],y[j,1,0,s],s) if m!=2 else old
        assert np.allclose(E[:,m],h)
        assert np.allclose(P[:,m],q@(A[j,t]+h[:,None,None]*D[j,t]))
        p=P[:,m,:,0].argmax(1)
        if m not in (1,2):h=update(h,q[j,p,None],T[j,p,None],t)
        assert np.allclose(E[:,m+6],h)
    reg=T[:,:,0].max(1)[:,None]-T[np.arange(len(P))[:,None],P[:,:,:,0].argmax(2),0]
    err=np.mean((P-T[:,None])**2,(2,3))
    
    I=np.arange(len(t))
    for m,mask in enumerate([I<2048,(I>=2048)&(I<4096),I>=4096,(I>=4096)&F,(I>=4096)&~F]):
        for h,H in enumerate([reg,err]):
            idx=2*m+h
            assert np.allclose(H[mask].mean(0),r['cost'][idx])
            z=np.flatnonzero(mask)
            for ex,j in zip(r['data'][idx],[z[0],z[H[z,0].argmax()]]):
                assert ex['i']==j and np.array_equal(ex['pred'],P[j]) and np.array_equal(ex['truth'],T[j])
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(check,range(12)))
    a=np.array(json.loads((here/'estimates.json').read_text()))
    v=np.array([r['cost'] for r in rows])
    idx=np.random.default_rng([810,1]).integers(0,12,(50000,12))
    d=v-v[:,:,:1]
    assert np.allclose(a[:,:,0],d.mean(0)) and np.array_equal(a[:,:,3],(d>0).sum(0))
    for i in range(v.shape[1]):assert np.allclose(a[i,:,1:3],np.quantile(d[:,i][idx].mean(1),[.025,.975],0).T)
    assert np.array_equal(v,np.load(here/'scores.npy'))
    print(v.mean(0).round(5))
    print(a[4:6,:,1:3].round(5))
    print(a[2:,1,1:3].round(5))
    for i in [4,5]:print(i,[np.flatnonzero(d[:,i,j]<=0).tolist() for j in range(1,6)])
