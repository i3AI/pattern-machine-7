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
for k,r in enumerate(rows):
    X,Y,z,Q,P,dom,known,target,V=world(k)
    s=np.asarray(old[1][k]['trajectory'])
    eq(target[:4094],s[2:4096,4:]);eq(target[20480:-2],s[4098:,4:])
    eq(z[2:4096],target[:4094]);eq(z[20482:],target[20480:-2])
    eq(Y[1:4096,:,:2],s[1:4096,:4].reshape(-1,2,2))
    _,_,e,f,*_=next(motor.stream(k))
    eq(z[4114:20480],target[4096:20462]+f[:16366,:2])
    F=np.column_stack([np.ones(len(X)),X.reshape(len(X),48)])
    H=np.zeros_like(Y);S=H.copy();L=H.copy()
    features=[]
    for i,j in pairs:
        q=np.einsum('bi,bj->bij',X[:,i]@P[i],X[:,j]@P[j]).reshape(len(X),64)
        features.append(np.c_[np.ones(len(X)),X[:,i],X[:,j],q])
    preds=np.zeros((len(X),8,2))
    for b in range(2,48):
        t=b*512;rec=r['routes'][b];test=np.arange(t,t+512)
        dist=np.sum((np.abs(X[:t]).reshape(b,512,48).mean(1)-np.abs(X[t]).reshape(-1))**2,1)
        blocks=sorted(np.argsort(dist)[:24]);eq(blocks,rec['blocks'])
        ids=np.concatenate([np.arange(i*512,(i+1)*512) for i in blocks])
        same=np.where(dom[:t]==dom[t])[0][-12288:]
        def keep(q,d,truth):
            return np.intersect1d(q,np.where(np.isfinite(truth[d:t+1].reshape(t+1-d,-1)).all(1))[0],assume_unique=True)
        risk=[]
        for f in features:
            for d in (1,6):
                a=keep(ids[:-512],d,Y);v=keep(ids[-512:],d,Y)
                w=solve(f[a],Y[a+d].reshape(len(a),24))
                risk.append(((Y[v+d]-(f[v]@w).reshape(-1,2,12))**2).mean((0,2)))
        eq(risk,rec['near']);opts=np.argmin(risk,axis=0);eq(opts,rec['options'])
        for dest,train,edges in [(H,ids,opts),(L,ids,[1,11]),(S,same,[2*j+dom[t] for j in known])]:
            if len(train)<1024:continue
            for j,edge in enumerate(edges):
                d=(1,6)[edge%2];a=keep(train,d,Y);i,l=pairs[edge//2]
                dest[test,j]=replay(X[a][:,[i,l]],Y[a+d,j],Q[j],X[test][:,[i,l]])[0]
        def calc(h,d,train,val=False,offset=0):
            a=keep(train[:-512] if val else train,d,z)
            v=keep(train[-512:],d,z) if val else test
            if h is None:out=F[v]@solve(F[a],z[a+d])
            else:out=replay(h[a],z[a+d],Q[2],h[v-offset])[0]
            return ((out-z[v+d])**2).mean() if val else out
        costs=[calc(h,d,ids,True) for h in (None,H) for d in (2,18)]
        eq(costs,rec['costs']);j=np.argmin(costs);assert rec['best']==j
        d=[2,18][np.argmin(costs[:2])];e2=[2,18][np.argmin(costs[2:])]
        linear=calc(None,d,ids);recur=calc(H,e2,ids)
        cd=min([2,18],key=lambda lag:calc(None,lag,np.arange(t),True))
        specialist=calc(S if dom[t] else None,18 if dom[t] else 2,same) if len(same)>=1024 else np.zeros_like(linear)
        preds[test,:7]=np.stack([linear if j<2 else recur,linear,recur,calc(None,cd,np.arange(t)),calc(L,18,ids),specialist,linear if j<2 else calc(H,e2,ids,False,1)],1)
    for e in r['samples']:
        t=e['t']
        for key,a in dict(out=preds[t],x=X[t],target=target[t],v=V[t],messages=H[t],previous=H[t-1],special=S[t],fixed=L[t]).items():eq(e[key],a)
    picks=np.einsum('bmd,bvd->bmv',preds,V).argmax(2)
    reward=(V*target[:,None]).sum(2)
    loss=np.stack([np.mean((preds-target[:,None])**2,2),reward.max(1)[:,None]-reward[np.arange(len(V))[:,None],picks]],1)
    eq(loss.reshape(48,512,2,8).mean(1),r['loss'])
    eq(np.vstack([loss[a:b].mean(0) for a,b in windows]),r['cost'])
    print(k,flush=True)
draws=np.random.default_rng([596,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,3]):
        diff=a-a[:,:,[ref]]
        for m in range(10):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
