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
def first(b):return np.c_[b[:,0,:2],b[:,1,:2]]
def check(out,truth,g):
    vals=np.stack(out,axis=1).reshape(len(g),16,3,4)
    guess=np.linalg.norm(vals-g[:,None,None],axis=-1).argmin(1)
    cost=np.mean((truth.reshape(len(g),16,4)-g[:,None])**2,2)
    pick=np.column_stack([guess,np.zeros(len(g),int),cost.argmin(1)])
    return pick,cost[np.arange(len(g))[:,None],pick]-cost.min(1)[:,None]
for k,r in enumerate(rows):
    it=stream(k);R,(x,b,y),e,f,(px,pb,py),pg=next(it)
    X=np.zeros((3,end,4,12));B=np.zeros((3,end,2,12));H=np.zeros_like(B);Y=np.zeros((3,end,4))
    X[:,:1024]=x;B[:,:1024]=b+e[:1024];Y[:,:1024]=y+f[:1024]
    chosen=np.array([[int(s,16) for s in a] for a in r['choices']]).T
    losses=[];pr=[]
    for step,((x,b,y),g) in enumerate(it):
        t=1024+step*512;probe=t in [5120,13312];joint=5120<=t<13312
        test=np.concatenate([x,px]) if probe else x
        lo=[];up=[]
        for j in range(3):
            limit=min(t,5120) if j==1 else t
            sl=slice(0,limit-6+1);sub=slice(1024,limit-18+1)
            h=np.stack([replay(X[j,sl,a:a+2],B[j,sl,a//2],R[a//2],test[:,a:a+2])[0] for a in [0,2]],1)
            lo.append(h)
            if probe or joint:up.append(replay(H[j,sub],Y[j,sub],R[2],h,int(j==2))[0])
        if probe:
            pr.extend([check([first(h[8192:]) for h in lo],first(pb),pg)[1],check([a[8192:] for a in up],py,pg)[1]])
        out=[v[:8192] for v in up] if joint else [first(h[:8192]) for h in lo]
        truth=y if joint else first(b)
        ids,reg=check(out,truth,g);eq(ids,chosen[step*512:(step+1)*512])
        losses.append(reg.mean(0))
        for j in range(3):
            sl=slice(t,t+512);a=16*np.arange(512)+ids[:,j]
            X[j,sl]=x[a];B[j,sl]=b[a]+e[sl];H[j,sl]=lo[j][a];Y[j,sl]=y[a]+f[sl]
        for example in r['samples']:
            i=example['t']-t
            if 0<=i<512:
                v=slice(i*16,i*16+16)
                for key,data in dict(goal=g[i],inputs=x[v],preds=[a[v] for a in out]+[truth[v]],target=b[v],early=[a[v] for a in lo],actual=truth[v],choices=ids[i],regret=reg[i]).items():eq(example[key],data)
    eq(losses,r['blocks']);eq(pr,r['probes'])
    p=np.mean(pr,1)
    eq(r['cost'],np.vstack([np.mean(losses[a:b],0) for a,b in [(0,8),(8,12),(20,24),(24,32)]]+list(p)+[p[2]-p[0],p[1]-p[3]]))
    print(k,flush=True)
draws=np.random.default_rng([590,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,1,4]):
        diff=a-a[:,:,[ref]]
        for m in range(10):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
