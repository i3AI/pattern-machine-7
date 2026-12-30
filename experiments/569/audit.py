from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
def ridge(x,y):return np.linalg.solve(x.T@x+1.1*np.eye(x.shape[1]),x.T@y)
for r in rows:
    n,k,j=r['n'],r['seed'],r['condition'];m=n//2;L=12*n
    x,y,f,i,s,eps,v,noise,q=old.setup(k,n,int(j==1))
    rng=np.random.default_rng([566,k,n])
    z=rng.normal(size=x.shape);rng.normal(size=(32,32))
    rot=(np.c_[z[:,:4],z[:,12:16]] if j==2 else z[:,8*j:8*j+8]).copy().reshape(-1,4,2)
    angles=np.array([.11,.23,.39,.62])
    for _ in range(8):
        a,b=rot.transpose(2,0,1)
        rot=np.stack([a*np.cos(angles)+b*np.sin(angles),b*np.cos(angles)-a*np.sin(angles)],-1)
    y[:,8:]=rot.reshape(-1,8)@np.linalg.qr(rng.normal(size=(8,8)))[0]
    signed=x[i]+s[:,None]*eps[:len(i)]
    early=np.zeros_like(signed)
    A=np.zeros_like(x);counts=np.zeros((len(x),1))
    for b in range(n):
        ids=np.where(i==b)[0]
        early[ids[1:]]=np.cumsum(signed[ids[:-1]],0)/(np.arange(1,len(ids))[:,None]+1.1)
        A[b]=signed[ids].sum(0);counts[b]=len(ids)
    W=ridge(early[:L-7],v[:L-7]*s[:L-7,None])
    ix=i[L:L+24];assert len(set(ix))==24 and max(ix)<n
    X=early[L:L+24];Y=y[ix,8:]+s[L:L+24,None]*noise
    maps=[p@ridge(X@p,Y) for p in (W,np.eye(32),f)]
    errors=[]
    for l in range(24):
        stop=max(0,l-7)
        errors.append([X[l]@p@ridge(X[:stop]@p,Y[:stop])-Y[l] for p in [W,np.eye(32)]])
    E=np.array(errors).transpose(1,0,2)
    S=E.transpose(0,2,1)@E
    eq(S,r["errors"])
    eig,V=np.linalg.eigh(S[1]-S[0])
    P=V[:,eig>0]@V[:,eig>0].T
    eq(P,r["P"]);assert r["rank"]==sum(eig>0)
    a,b=maps[:2]
    maps=[a@P+b@(np.eye(8)-P),[a,b][np.trace(S,axis1=1,axis2=2).argmin()],(a+b)/2,b@P+a@(np.eye(8)-P),a,b]
    previous=A[:n]/(counts[:n]+1.1)@W
    for h,path in enumerate(r['paths']):
        actions=np.r_[(i+1)*s,path['actions']]
        ids=abs(actions)-1;sg=np.sign(actions)
        pulse=sg[:,None]*y[ids]
        states=np.zeros_like(pulse)
        for l in range(len(pulse)):states[l]=states[l-1]*.9+pulse[l]
        loss=np.square(states[len(i):]-q).reshape(-1,2,8).mean(2)
        eq(path['loss'],loss)
        C=A.copy();D=counts.copy()
        for t,g in enumerate(q):
            l=t+len(i);b=ids[l];sign=sg[l];z=C/(D+1.1)
            out=np.c_[z@W,z@maps[h]] if h<6 else y
            if t==3*m:
                eq(z[:n]@W,previous)
                mse=np.square(out[n:,8:]-y[n:,8:]).mean()
            menu=np.arange(n,n+m) if t<3*m else np.arange(n)
            width=16 if t<3*m else 8
            base=states[l-8]
            for u in range(l-7,l):base=.9*base+sg[u]*out[ids[u]]
            base=.9*base
            trials=np.vstack([out[menu],-out[menu]])+base-g
            pick=np.argmin(np.linalg.norm(trials[:,:width],axis=1))
            assert actions[l]==np.r_[menu+1,-menu-1][pick]
            for e in path['samples']:
                if t==e['t']:
                    for key,val in dict(goal=g[:width],state=states[l-8],truth=states[l],early=z[b],fixed=z[b]@f,pending=actions[l-7:l],pulse=sign*out[b],correct=pulse[l],press=actions[l],out=base+sign*out[b]).items():eq(e[key],val)
            C[b]+=x[b]+sign*eps[l];D[b]+=1
        cost=[*loss[:3*m].mean(0),loss[:3*m].mean(),loss[3*m:,0].mean(),mse]
        eq(path['cost'],cost);eq(np.array(r['cost'])[:,h],cost)
    assert r['win']==[r['cost'][2][0]<r['cost'][2][l] for l in (1,2,3)]
draw=np.random.default_rng([569,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,2,4,5,6]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Verified physics, calibration, delayed choices, samples, retention, losses and summaries')
