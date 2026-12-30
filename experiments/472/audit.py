from run import *
R=load(472);assert [q['seed'] for q in R]==list(range(43200,43220))
for r,v,z,t,q in zip(*map(load,[463,465,470,471]),R):
    W,H,A,D=source(r,v,z,t)
    Q,u,b,s=world(q['seed'],D)
    for k,x in zip(['Q','u','v','signal'],[Q,u,b,s]):assert np.array_equal(q[k],x)
    assert np.array_equal(s[:,0,:65],s[:,1,:65])
    def polar(y):
        m=u.T@y
        l,e=np.linalg.eigh(m.T@m)
        return m@(e/np.sqrt(l))@e.T
    P=polar(b);F=polar(np.roll(b,12,axis=0))
    assert np.allclose(P,q['P']) and np.allclose(F,q['F'])
    p=np.array(q['pred']);assert np.array_equal(p[:,0,:,:65],p[:,1,:,:65])
    seq=s.reshape(-1,81,8);n=len(seq)
    for j,(w,g) in enumerate(zip([W,W,W,W,W[:0],H,A],[P,Q,F,np.eye(8),P,P,P])):
        bank=np.stack([g.T@m@g for m in w]) if len(w) else w
        assert np.allclose(np.array(q['banks'][j]).reshape(-1,8,8),bank)
        U=np.tile(8*np.eye(8),(n,1,1));V=np.zeros_like(U)
        for i in range(80):
            x=seq[:,i];y=seq[:,i+1]
            fit=np.linalg.solve(U,V)
            extra=np.broadcast_to(bank,(n,*bank.shape)) if j==5 else fit[:,None]@bank
            hypotheses=np.concatenate([fit[:,None],np.zeros_like(fit[:,None]),extra],1)
            out=np.einsum('ni,nkij->nkj',x,hypotheses)
            pr=np.r_[51.,np.ones(len(w)+1)/(1+len(w))]/52
            assert np.allclose((out*pr[None,:,None]).sum(1),p[:,:,j,i].reshape(n,8),atol=1e-7,rtol=0)
            var=np.sum(x*np.linalg.solve(U,x[...,None])[...,0],1)
            variance=.04+np.column_stack([var,(x*x).sum(1)[:,None]*np.r_[.125,np.full(len(w),.02)]])
            k=(np.log(pr)-4*np.log(variance)-.5*((y[:,None]-out)**2).sum(2)/variance).argmax(1)
            U[k==1]=8*np.eye(8);U[k>1]=50*np.eye(8)
            V[k>0]=U[k>0]@hypotheses[k>0,k[k>0]]
            U+=25*x[:,:,None]*x[:,None];V+=25*x[:,:,None]*y[:,None]
    err=((p-s[:,:,None,1:])**2).mean(4)
    m=np.stack([err[:,:,:,i:k].mean((0,3)) for i,k in [(64,65),(65,72),(72,80),(0,80)]],1)
    assert np.allclose(m,q['means'])
    for j in [0,1]:
        tests=[m[0,1,j]/m[0,1,k]<=.75 for k in range(2,7)]+[m[1,1,j]<=m[1,1,4]*1.2+.01,m[:,3,j].sum()<=1.05*m[:,3,4].sum()+.01]
        if not j:assert tests==q['tests']
        assert all(tests)==q[['passed','opportunity'][j]]
a=np.array([q['means'] for q in R])
print(a.mean(0).round(5),a.std(0,ddof=1)[:,:,0].round(4))
for k in ['passed','opportunity']:print(k,[q['seed'] for q in R if not q[k]])
print([np.flatnonzero(~col).tolist() for col in np.array([q['tests'] for q in R]).T])
print('relative matrix error',np.mean([np.linalg.norm(np.array(q['P'])-q['Q'])/np.sqrt(8) for q in R]))
