from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def replay(x,y,R,test,mode=0):
    comp=[];train=[]
    for j in range(2):
        if mode in [1,3]:P=np.eye(12)[:,:12 if mode==1 else 4]
        else:
            b=x[:,1-j]@R[1-j]
            if mode==2:b=np.roll(b,1,axis=0);b[0]=0
            target=np.einsum('bi,bj->bij',y,b).reshape(len(x),-1)
            P=np.linalg.svd(solve(x[:,j],target),full_matrices=False)[0][:,:4]
        comp.append(test[:,j]@P);train.append(x[-512:,j]@P)
    h=np.stack(comp,axis=1)
    return lift(h)@solve(lift(np.stack(train,axis=1)),y[-512:]),h
prior=json.loads((here.parent/'591'/'results.json').read_text())
for k,r in enumerate(rows):
    R,B,U,g,noise,Q,X,Y,A,Z,d=setup(k,prior[k])
    def lower(t,a):
        return np.stack([replay(A[:t,j],Z[:t,j],Q[j],a[:,j])[0] for j in range(2)],1)
    H=np.vstack([lower(t,A[t:t+512]) for t in [1024,1536]])[:-1]
    def upper(h):return replay(H,Y[1026:2049],Q[2],h)[0]
    p=lower(2048,A[2048:3071]);q=upper(p)
    E=np.c_[Y[2050:3073]-q,X[2049:3072,1]-p[:,1,:2]]
    W=solve(E,X[2049:3072,0]-p[:,0,:2]);S=solve(E[:,:2],X[2049:3072,0]-p[:,0,:2])
    D=solve(np.c_[Y[2050:3073],Y[2049:3072],X[2049:3072,1],np.ones(1023)],X[2049:3072,0])
    losses=[];T=np.arange(1024);t=T+3072
    for j in range(6):
        st=np.array(r['trajectory'])[:,j];x=st[:,:4].reshape(-1,2,2);y=st[:,4:6];est=st[:,6:]
        eq(x[0],X[-1]);eq(y[0],Y[-1]);eq(est[0],x[0,0])
        eq(y[1:],np.tanh(.7*y[:-1]+.45*x[:-1].sum(1)))
        a=np.zeros((1024,16,2,2,12));a[:,:,:,:,0]=1;a[:,:,:,0,1:3]=x[:,None];a[:,:,0,0,1:3]=est[:,None];a[:,:,:,0,3:5]=y[:,None,None];a[:,:,:,0,5:]=noise[t,None];a[:,:,:,1,1:3]=U[t]
        h=lower(2048,a.reshape(-1,2,2,12)).reshape(1024,16,2,12)
        pred=h[:,:,:,:2].reshape(1024,16,4)
        choice=np.linalg.norm(pred-g[t,None],axis=2).argmin(1)
        eq(choice,np.array(r['choices'])[:,j])
        forecast=upper(h[T,choice]);p0=h[T,choice,0,:2];p1=h[T,choice,1,:2]
        E=np.c_[y[2:]-forecast[:-2],x[1:-1,1]-p1[:-2]]
        b=p0[:-2].copy()
        if j==0:b+=E@W
        if j==1:b+=E[:,:2]@S
        if j==2:b[1:]+=E[:-1]@W
        if j==4:b=np.c_[y[2:],y[1:-1],x[1:-1,1],np.ones(1022)]@D
        b=b.clip(-1,1)
        a2=a[T[1:-1],choice[1:-1]].copy();a2[:,0,0,1:3]=b
        if j==5:eq(est,x[:,0])
        else:
            eq(est[1],p0[0].clip(-1,1));eq(est[2:],lower(2048,a2)[:,0,:2].clip(-1,1))
        target=np.stack([np.tanh(.73*(x[:,l]@R[l].T)[:,None]+.65*U[t,:,l]@B[l].T+.12*y[:,None]+(d[:,None] if not l else 0)) for l in [0,1]],2)
        eq(x[1:],target[T,choice][:-1])
        err=np.mean((target-g[t].reshape(1024,1,2,2))**2,3);dist=err.mean(2)
        losses.append(np.c_[np.mean((est-x[:,0])**2,1),err[T,choice],dist[T,choice]-dist.min(1)][2:])
        for e in r['samples']:
            i=e['t']-3072
            for key,val in dict(preds=pred[i],actual=target[i].reshape(16,4),forecast=forecast[i-2],evidence=E[i-2],previous=y[i-1],lastpush=U[t[i-1],choice[i-1],0],revised=b[i-2],prior=h[i-2,choice[i-2]],state=st[i],vis=x[i-1,1],loss=losses[-1][i-2]).items():eq(np.array(e[key])[j] if key!='loss' else np.array(e[key])[:,j],val)
    loss=np.stack(losses,2);eq(loss,r['loss']);eq(loss.mean(0),r['cost'])
draws=np.random.default_rng([592,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,4]):
        diff=a-a[:,:,[ref]]
        for m in range(4):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
