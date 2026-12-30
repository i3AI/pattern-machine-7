from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
for key,v in estimate(rows).items():check(v,s[key])
def fit(X,Y):
    n=len(X)
    if n==0:return np.zeros((X.shape[-1],))
    w=.9**np.arange(n-1,-1,-1)[:,None]
    return np.linalg.solve(((X.transpose(0,2,1)@X)*w[:,:,None]).sum(0)+(.1+.9**n)*np.eye(X.shape[-1]),((X.transpose(0,2,1)@Y[...,None])*w[:,:,None]).sum(0)[:,0])
for r in rows:
    k=r['seed'];y=old.world(k)
    assert y.shape==(1152,28,28)
    coarseY=y.reshape(-1,7,4,7,4).mean((2,4))
    L=(y-.5).reshape(-1,14,2,14,2).transpose(0,1,3,2,4).reshape(-1,196,4)
    P=np.concatenate([L[:-1],L[1:]],2)
    samples={e['t']:e for e in r['samples']}
    histories=[[] for _ in range(5)];values=[]
    for t,out,msg,p,U,V in network(y):
        check(msg[:,3],np.roll(msg[:,0],5,2))
        check(p.reshape(196,5)@U,msg[1,0].reshape(196,2))
        check(P[t-1]@V/2,msg[1,1].reshape(196,2))
        check(P[t-1].reshape(196,2,4).mean(2),msg[1,2].reshape(196,2))
        for j in range(5):
            a=msg[:,j] if j<4 else P[[t-3,t-1]].reshape(2,14,14,8)
            x=a.reshape(2,7,2,7,2,-1).transpose(1,3,0,2,4,5).reshape(49,-1)
            histories[j].append(x)
        if t in samples:
            e=samples[t]
            for key,v in [('x',y[t-3:t+1]),('local',p+.5),('out',out),('msg',msg),('target',coarseY[t+4])]:check(e[key],v)
            ids=np.arange(4,t-3,2)
            for j,H in enumerate(histories):
                w=fit(np.array(H)[:len(ids)],coarseY[ids+4].reshape(-1,49)-.5)
                check((H[-1]@w+.5).clip(0,1),out[j].flatten())
            w=fit(P[:t-1],L[2:t+1].mean(2))
            check(P[t-1]@w,p[:,:,0].ravel())
        if t%24 in (4,8,12,16):
            check(out[-1],coarseY[t])
            a=out-coarseY[t+4];b=np.diff(a,axis=2,append=a[:,:,:1])
            values.append([(v*v).mean((1,2)) for v in (a,b)])
    check(values,r['values']);check(np.concatenate([np.array(values)[i].mean(0) for i in split(k)]),r['cost'])
    if k<2:
        alt=y[:514].copy();alt[509:]=1-alt[509:]
        c=list(network(alt))
        for a,b in zip(c,network(y)):
            if a[0]<=508:check(a[1],b[1])
print('Delayed ridge refits, image alignment, prefixes, examples and splits verified')

