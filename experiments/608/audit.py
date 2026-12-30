from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def fit(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)
def directions(x,y):
    return np.linalg.svd(fit(x,y),full_matrices=False)[0][:,:4]
for k,row in enumerate(rows):
    z,labels,_=src.world(k);x=z[:-1];y=z[1:]
    r=np.random.default_rng([608,k]);R=np.linalg.qr(r.normal(size=(64,4)))[0]
    q=r.normal(size=(3072,8,8,8));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    d=np.einsum('tij,tik->tijk',x,y).reshape(-1,8,64)
    l=np.stack([d[i:i+4].mean(0) for i in range(len(d)-4)])
    h=np.stack([x[i+4:i:-1].transpose(1,0,2).reshape(8,32) for i in range(len(d)-4)])
    T=labels[np.arange(len(d))//12];loss=[];excess=[]
    for t in range(128,3072,64):
        first=max(4,t-512);n=(t-first)*8
        L=l[:t-4].reshape(-1,64);H=h[:t-4].reshape(-1,32)
        U=directions(L,d[4:t].reshape(-1,64));V=directions(H,y[4:t].reshape(-1,8))
        Q=np.linalg.svd(L.T@L)[0][:,:4]
        segment=slice(first-4,t+60)
        m=l[segment]@U
        contexts=[m,m.mean(1)[:,None,:].repeat(8,1),m[:,(np.arange(8)+1)%8],l[segment]@R,l[segment]@Q,h[segment]@V]
        X=x[first:t+64].reshape(-1,8);Y=y[first:t].reshape(-1,8)
        out=[]
        for ctx in contexts:
            f=np.c_[X,np.einsum('ni,nj->nij',ctx.reshape(-1,4),X).reshape(-1,32)]
            out.append(f[n:]@fit(f[:n],Y))
        out.append(X[n:]@fit(X[:n],Y))
        tag=np.empty((64,8,8))
        for i in range(3):
            a=T[:t]==i;b=T[t:t+64]==i
            tag[b]=x[t:t+64][b]@fit(x[:t][a],y[:t][a])
        p=np.stack([a.reshape(64,8,8) for a in out]+[tag],1)
        g=slice(t,t+64)
        true=(q[g]@y[g,...,None])[...,0]
        pick=(q[g,None]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)[:,None]-true[np.arange(64)[:,None,None],np.arange(8),pick]
        err=((p-y[g,None])**2).mean(-1);excess.extend(err[:,0]-err[:,6])
        loss.extend(np.stack([err.mean(2),reg.mean(2)],1))
        for e in row['samples']:
            u=e['t'];b=e['site'];j=u-t
            if 0<=j<64:
                for name,val in dict(x=z[u-4:u+1],target=z[u+1,b],pred=p[j,:,b],pick=pick[j,:,b],true=true[j,b],tag=T[u,b]).items():eq(e[name],val)
                for v,c in zip(e['code'],contexts):eq(np.sort(abs(np.array(v))),np.sort(abs(c[-64+j,b])))
    eq(loss,row['loss'])
    for n in range(6):
        a,b=[(128,160),(160,208),(208,256)][n%3]
        g=[t-128 for i in range(a,b) for t in range(i*12+(5 if n>=3 else 0),i*12+12)]
        eq(np.mean(np.array(loss)[g],0),row['cost'][n])
        h,i=np.unravel_index(np.array(excess)[g].argmax(),(len(g),8))
        for e,(u,v) in zip(row['samples'][2*n:2*n+2],[(g[0],0),(g[h],i)]):eq([e['t'],e['site']],[u+128,v])
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([608,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,7)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
