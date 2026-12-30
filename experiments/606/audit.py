from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
old=json.load(open(here.parent/'605'/'results.json'))
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def simulate(z,g,h,j):
    if j==1:g=np.tile(np.eye(8),(3,1,1));h=np.zeros_like(g)
    if j==3:
        idx=np.arange(8)-3
        g=g[:,idx][:,:,idx];h=h[:,idx][:,:,idx]
    g=g.copy();h=h.copy()
    start=768 if j in (1,2) else 0
    past=np.full((8,6),3,int);log=np.zeros(7);C={};prev=z[0] if not start else z[start]
    for t in range(start,len(z)-1):
        x,y=z[t:t+2]
        if j==3 and t<768:
            x=x[:,idx];y=y[:,idx]
            if not t:prev=x
        opts=np.concatenate([x@np.linalg.solve(g,h),x[None],(2*x-prev)[None]])
        keys=[[tuple(p[6-d:]) for p in past] for d in range(7)]
        a=np.array([[C.setdefault(key,np.ones(5)) for key in group] for group in keys])
        p=a/a.sum(-1,keepdims=True)
        if t>=768:
            u=np.average(p,axis=0,weights=np.exp(log-log.max()))
            yield np.sum(opts*u.T[:,:,None],axis=0)
        win=((opts-y)**2).sum(-1).argmin(0)
        for i in range(3):
            m=win==i;g[i]+=x[m].T@x[m];h[i]+=x[m].T@y[m]
        past=np.column_stack([past[:,1:],win]);prev=x
        log=.99*log+np.log(p[:,np.arange(8),win]).mean(1)
        for group in keys:
            for key,b in zip(group,win):C[key][b]+=5
for k,row in enumerate(rows):
    z,q,G,H=src.source(k);t=np.arange(768,len(z)-4)
    x=z[t];a=z[t-1]
    sig=np.stack([np.stack(list(simulate(z,G,H,j)))[:len(t)] for j in range(4)]+[a,2*x-a,x],1)
    f=np.concatenate([np.broadcast_to(x[:,None],sig.shape),sig],3)
    pred=np.broadcast_to(x[:,None],sig.shape).copy()
    for j in range(6):
        for i in range(4,len(x),16):
            train=np.arange(0,i-3,16)
            assert t[train[-1]]+4==t[i]
            W=np.linalg.lstsq(np.vstack([f[train,j].reshape(-1,16),np.eye(16)]),np.vstack([(z[t[train]+4]-x[train]).reshape(-1,8),np.zeros((16,8))]),rcond=None)[0]
            pred[i:i+16,j]+=f[i:i+16,j]@W
    y=z[t+4];true=(q[t]@y[...,None])[...,0]
    pick=(q[t,None]@pred[...,None])[...,0].argmax(-1)
    reg=true.max(-1)[:,None]-true[np.arange(len(t))[:,None,None],np.arange(8),pick]
    err=((pred-y[:,None])**2).mean(-1)
    loss=np.stack([err.mean(2),reg.mean(2),((sig-z[t+1,None])**2).mean((2,3))],1)
    eq(loss,row['loss']);eq(loss[:,2,0],np.array(old[k]['loss'])[t,0,0])
    for n in range(6):
        g=[i-768 for b in range(4,12) if (2 if b%2 else (b//2+k)%2)==n%3 for i in range(192*b,192*b+(48 if n>=3 else 188)) if i>=784]
        eq(loss[g].mean(0),row['cost'][n])
        h,j=np.unravel_index((err[g,0]-err[g,4]).argmax(),(len(g),8))
        for e,(i,b) in zip(row['samples'][2*n:2*n+2],[(g[0],0),(g[h],j)]):
            for name,val in dict(t=t[i],site=b,x=z[t[i]-1:t[i]+1,b],target=y[i,b],pred=pred[i,:,b],signal=sig[i,:,b],near=z[t[i]+1,b],pick=pick[i,:,b],true=true[i,b]).items():eq(e[name],val)
    print(k,flush=True)

a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([606,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,2,4)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
