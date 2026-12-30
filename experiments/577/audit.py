from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-6)
def ridge(X,y):
    return np.linalg.solve(X.T@X+1.1*np.eye(X.shape[1]),X.T@y)
def design(x,v):
    return np.c_[x,v,np.einsum('ij,ik->ijk',x,v).reshape(len(x),x.shape[1]**2)]
for r in rows:
    k=r['seed'];d=r['d']
    (X,E,a,L,show,fixed,known),clean,y,port=world(k,d)
    rng=np.random.default_rng([577,k,d]);U=np.linalg.qr(rng.normal(size=(12,12)))[0]
    z=np.random.default_rng([576,k,d]).choice([-1.,1.],(3072,d))
    eq(z[:,:12]@U,clean);eq(known,U[:4].T);eq(E,clean+.6*rng.normal(size=clean.shape))
    eq(fixed,np.linalg.qr(rng.normal(size=(12,4)))[0])
    mask=~port.copy();mask[1:]&=(z[1:,0]+z[:-1,1])!=2
    eq(show,mask);eq(y,r['target'])
    p=np.empty_like(E)
    for j in [0,1]:
        G=1.1*np.eye(d);H=np.zeros((d,12))
        for t in np.flatnonzero(port==j):
            u=X[t,j*d:(j+1)*d];p[t]=u@np.linalg.solve(G,H)
            G+=np.outer(u,u);H+=np.outer(u,E[t])
    v=np.zeros_like(p)
    for t in range(1,len(p)):v[t]=.6*v[t-1]+.8*p[t-1]
    F=design(p,v);out=np.zeros((3072,6));over=[]
    for t in range(0,3072,32):
        ix=np.flatnonzero((np.arange(len(y))+4<=t)&show);slice_=slice(t,t+32)
        goal=a[ix]*L[ix];w=ridge(F[ix],goal)
        out[slice_,4]=F[slice_]@w
        M=w[24:].reshape(12,12)
        B=np.linalg.svd(np.hstack([M,M.T]),full_matrices=False)[0][:,:4]
        energy=np.linalg.eigh(p[:t].T@p[:t])[1][:,-4:]
        projectors=[B,energy,fixed,known]
        if t in (1024,2048,2560):over.append([np.trace(known.T@P@P.T@known)/4 for P in projectors])
        for j,P in enumerate(projectors):
            z1=design(p[ix]@P,v[ix]@P);z2=design(p[slice_]@P,v[slice_]@P)
            out[slice_,j]=z2@ridge(z1,goal)
        for e in r['examples']:
            h=e['t']
            if t<=h<t+32:
                for key,val in dict(x=X[h,int(port[h])*d:(int(port[h])+1)*d],p=p[h],v=v[h],out=out[h],target=y[h],early=clean[h],read=E[h],action=a[h],late=L[h],visible=show[h]).items():eq(e[key],val)
                for j,P in enumerate(projectors):
                    a1=np.stack([p[h],v[h]])@P;a2=np.array([e['current'][j],e['past'][j]])
                    eq(a1@a1.T,a2@a2.T)
    eq(over,r['overlap']);eq(out,r['out'])
    for h,ix in enumerate(old.windows(port,mask)):
        eq(ix.sum(),r['counts'][h])
        v=y[ix,None];est=np.array(r['out'])[ix]
        eq(np.square(v-est).mean(0),r['cost'][2*h]);eq((abs(v)-np.where(est>=0,1,-1)*v).mean(0),r['cost'][2*h+1])
    assert r['win']==[r['cost'][l][0]<r['cost'][l][4] for l in (4,10)]
draw=np.random.default_rng([577,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),o['cost'])
    for h,j in enumerate([0,1,3,4]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Verified mixed targets, delayed inputs, direct projected refits, orientation-invariant example pairs, scores and intervals')
