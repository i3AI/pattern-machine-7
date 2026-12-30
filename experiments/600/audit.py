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
def bank(k):
    X,B,Y,L,R,probe,target,g=src.world(k)
    it=src.src.stream(k);_,(x,b,y),e,f,_,_=next(it)
    eq(x,X[:1024]);eq(B[:1024]-e[:1024],b);eq(Y[:1024]-f[:1024,:2],x[:,0,:2])
    for j,((x,b,y),_) in enumerate(it):
        t=1024+j*512;sl=slice(t,t+512)
        ids=np.arange(512)*16+src.old[k]['chosen'][sl]
        eq(X[sl],x[ids]);eq(B[sl],b[ids]+e[sl])
        value=np.stack([x[:,0,0] if t<4096 or 10240<=t<16384 else y[:,0],x[:,0,1] if t<10240 else y[:,1]],1)
        eq(Y[sl],value[ids]+f[sl,:2])
        if t>=16384:
            a=max(16512-t,0)*16;s=max(0,t-16512)*16
            eq(target[s:s+8192-a],y[a:,:2]);eq(probe[110+s:110+s+8192-a],x[a:])
    eq(probe[:110],X[16384:16494])
    H=np.zeros((16384,2,12));state=np.zeros((len(probe),2,12))
    for t in range(1024,16385,512):
        for j in (0,1):
            a=X[:,2*j:2*j+2];test=a[t:t+512] if t<16384 else probe[:,2*j:2*j+2]
            p=replay(a[:t-5],B[:t-5,j],R[j],test)[0]
            if t<16384:H[t:t+512,j]=p
            else:state[:,j]=p
    return X,H,Y,L,R,probe,state,target,g
def decode(v):
    a=v[...,0];b=v[...,1]
    return np.stack([np.ones_like(a),a,b,a*b],-1)
def actual(v):
    a,b=v.T
    return a*b+np.tanh(a+b)-np.tanh(a-b)
def polynomial(x):
    a,b=x.T
    return np.c_[np.ones(len(x)),a,b,a*b,a*a,b*b]
for k,r in enumerate(rows):
    X,H,Y,L,R,probe,state,target,g=bank(k)
    Q=np.linalg.qr(np.random.default_rng([600,k]).normal(size=(2,2)))[0]
    eq(Q,r['Q']);Y=Y@Q
    intervals=[np.arange(a,b) for a,b in [(1024,4096),(4096,10240),(10240,16367)]]
    W=solve(polynomial(Y[:16349]),L[:16349]);eq(W,r['decoder'])
    F=np.c_[np.ones(len(X)),X.reshape(len(X),48)]
    M=[solve(F[i],Y[i])[1:] for i in intervals]
    ratio=[];axes=[]
    for a,b in [(0,1),(0,2),(1,2)]:
        D=M[a]-M[b];v,u=np.linalg.eigh(D.T@D)
        ratio.append(np.sqrt(v[0]/v[1]));axes.append(u[:,::-1])
    m=r['meta'];eq(ratio,m['ratio']);A=axes[np.argmin(ratio)]
    eq(np.abs(A),np.abs(m['frame']));A*=np.sign((A*m['frame']).sum(0))
    eq(r['alignment'],[np.max((Q@U)**2,1).mean() for U in [A,np.eye(2)]])
    chosen=[];stores=[]
    for j,U in enumerate([A,np.eye(2),Q.T]):
        pred=[];Z=Y@U
        for l,a in enumerate(intervals):
            def forecast(i,x,h):
                lin=np.c_[np.ones(len(x)),x.reshape(len(x),48)]@solve(F[i],Z[i])
                return np.stack([lin,replay(H[i],Z[i],R[2],h)[0]])
            v=a[-512:];p=forecast(a[:-512],X[v],H[v])
            paths=np.mean((p-Z[v])**2,1).argmin(0)
            eq(m['routes'][j]['paths'][l],paths)
            p=forecast(a,probe,state)
            pred.append(np.c_[p[paths[0],:,0],p[paths[1],:,1]])
        b=np.stack(pred,1);risk=np.mean((b[:110]-Z[16384:16494,None])**2,0)
        ids=risk.argmin(0);eq(risk,m['routes'][j]['risk']);eq(ids,m['routes'][j]['ids'])
        if j==0:whole=risk.sum(1).argmin();assert whole==m['whole']
        stores.append(b@U.T);chosen.append(np.c_[b[110:,ids[0],0],b[110:,ids[1],1]]@U.T)
    def contrasts(i,j):
        b=stores[i];A=b[:,1]-b[:,0];B=b[:,2]-b[:,0]
        u=np.stack([A[:110].ravel(),B[:110].ravel()],1)
        w=solve(u,(Y[16384:16494]-b[:110,0]).ravel()).clip(-1,1)
        eq(w,m['weights'][j]);return (b[:,0]+w[0]*A+w[1]*B)[110:]
    pair=target@Q
    code=np.stack([chosen[0],chosen[1],stores[0][110:,whole],contrasts(1,0),contrasts(0,1),chosen[2],pair,pair],1)
    pred=(polynomial(code.reshape(-1,2))@W).reshape(-1,8);true=actual(target);pred[:,-1]=true
    p=pred.T.reshape(8,-1,16).transpose(1,0,2);y=true.reshape(-1,16)
    choice=((p-g[:,None,None])**2).argmin(2);eq(choice,r['choices'])
    dist=(y-g[:,None])**2;reg=dist[np.arange(len(g))[:,None],choice]-dist.min(1)[:,None]
    loss=np.stack([np.mean((p-y[:,None])**2,2),reg,np.mean((code-pair[:,None])**2,2).reshape(-1,16,8).mean(1)],1)
    eq(loss,r['loss']);eq(loss.mean(0),r['cost'])
    for item in r['samples']:
        i=item['t']-16512;sl=slice(i*16,i*16+16);a=slice(110+16*i,126+16*i)
        for key,v in dict(x=probe[a],early=state[a],bank=np.stack(stores,1)[a],goal=g[i],preds=p[i],actual=y[i],pair=pair[sl],code=code[sl],choices=choice[i],regret=reg[i]).items():eq(item[key],v)
draws=np.random.default_rng([600,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,4]):
        diff=a-a[:,:,[ref]]
        for m in range(3):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
