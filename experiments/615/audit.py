from run import *
from pm7.integrated.r614.private import revise
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def replay(z,perm):
    G=np.tile(np.eye(8),(8,6,1,1));H=np.zeros_like(G)
    past=np.full((8,6),6,int);D={};log=np.zeros((8,7));idx=np.arange(8)
    for t,x in enumerate(z[:-1]):
        y=z[t+1]
        models=np.concatenate([(x[:,None,None]@np.linalg.solve(G,H))[:,:,0],x[:,None],(2*x-z[max(t-1,0)])[:,None]],1)
        keys=[[(i,*r[6-d:]) for d in range(7)] for i,r in enumerate(past)]
        a=np.array([[D.setdefault(key,np.ones(8)) for key in group] for group in keys])
        p=a/a.sum(2,keepdims=True);w=np.exp(log-log.max(1,keepdims=True))
        prior=np.einsum("id,ids->is",w/w.sum(1,keepdims=True),p)
        yield prior[idx[:,None],perm],models[idx[:,None],perm]
        win=((models-y[:,None])**2).sum(2).argmin(1)
        log=.99*log+np.log(p[idx,:,win])
        for i,j in enumerate(win):
            if j<6:G[i,j]+=np.outer(x[i],x[i]);H[i,j]+=np.outer(x[i],y[i])
            for key in keys[i]:D[key][j]+=8
        past=np.column_stack((past[:,1:],win))
def norm(a):return (a+1/a.shape[-1])/(1+a.sum(-1,keepdims=True))
old=json.load(open(here.parent/'614'/'results.json'))
def calculate(z,m,perm):
    T=np.zeros((8,8,8,8));cost=np.zeros((8,8));idx=np.arange(8)
    for t,(b,o) in enumerate(replay(z,perm)):
        v=m[t,:4];y=z[t+1]
        adj=np.argsort(np.where(np.eye(8),np.inf,cost),kind='stable')[:,:3]
        edge=np.zeros((8,8),bool);edge[idx[:,None],adj]=True
        base=np.einsum('ij,ijd->id',b,o)
        win=((o-y[:,None])**2).sum(-1).argmin(1)
        label=np.eye(8)[win]
        a=(label-b)[v]
        translated=norm(T[:,v])@o[:,None]
        d=np.einsum('js,ijsd->ijd',a,translated)
        # Validate the linear transformation separately.
        verify=np.einsum('ijab,ja,ibd->ijd',norm(T[:,v]),a,o)
        assert np.max(abs(verify-d))<1e-8
        w=edge[:,v,None]
        def avg(x):return (x*w).sum(1)/w.sum(1).clip(1)
        p=base+np.stack([avg(d),np.zeros_like(base),d.mean(1),avg(np.einsum('js,ijsd->ijd',a[[3,0,1,2]],translated))])
        yield p,b,o,edge
        pred=(base-y)[:,None]+np.einsum('js,ijsd->ijd',label-b,norm(T)@o[:,None])
        cost=.95*cost+(pred**2).sum(-1)
        T=.98*T+np.einsum('ia,jb->ijba',label,label)
def metrics(q,y,p,mask):
    t=np.arange(len(y));h=mask[:,4:];true=(q@y[...,None])[...,0]
    act=(q[:,None]@p[...,None])[...,0].argmax(-1)
    reg=true.max(-1)[:,None]-true[t[:,None,None],np.arange(8),act]
    err=((p-y[:,None])**2).mean(-1)
    return np.stack([v[t[:,None],:,h].mean(1) for v in (err,reg)],1),act,true,err
for k,row in enumerate(rows):
    a,b,g,perm=data(k)
    orig,q0,_,_=vis.source(k)
    eq((q0*orig[1:,:,None]).sum(-1),(b[1]*b[0][1:,:,None]).sum(-1))
    for j,r in enumerate([a,b]):
        rng=np.random.default_rng([612,k,1-j]);eq(r[2],[rng.permutation(8) for _ in r[2]])
    A,B=[tuple(map(np.stack,zip(*calculate(x[0],x[2],perm)))) for x in (a,b)]
    eq(metrics(a[1],a[0][1:],A[0],a[2])[0][512:],np.array(old[k]['loss'])[:,:,[0,1,4,5]])
    def mix(x,y):return np.concatenate([x[:1536],y[:1152],x[1536:],y[1152:]])
    def pad(x):return np.concatenate([x,x[-1:]])
    z=mix(a[0],b[0]);q=mix(pad(a[1]),pad(b[1]))[:-1];mask=mix(pad(a[2]),pad(b[2]))[:-1]
    p,P,O,E=map(np.stack,zip(*calculate(z,mask,perm)))
    eq(p[:1535],A[0][:1535])
    isolated,ib,io=[mix(pad(A[i]),pad(B[i]))[:-1] for i in range(3)]
    pred=np.concatenate([p,isolated[:,:2],z[:-1,None]],1)
    loss,act,true,err=metrics(q,z[1:],pred,mask);eq(loss,row['loss'])
    best=np.stack([((m-z[1:,:,None])**2).mean(-1).min(-1)[np.arange(len(m))[:,None],mask[:,4:]].mean(1) for m in (O,io)],1)
    groups=[np.arange(i,j) for i,j in [(1088,1535),(2688,2752),(2752,3200),(3200,3264),(3264,4224)]]
    groups.extend([np.array([3073+192*h+i for h in range(6,12) if (2 if h%2 else (h//2+k)%2)==d for i in range(limit)]) for limit in (191,16) for d in range(3)])
    groups.append(np.array([1536+i for i in range(384,1151) if i%192!=191]))
    for i,ids in enumerate(groups):
        assert not set(ids)&{1535,2687,4224}
        eq(loss[ids].mean(0),row['cost'][i]);eq(best[ids].mean(0),row['best'][i])
        if i<5:
            tags=g[ids-(1152 if i else 0)]
            eq((E[ids]&(tags[:,:,None]==tags[:,None,:])).sum()/len(ids)/24,row['rate'][i])
        ex=np.take_along_axis(err[ids,0]-err[ids,1],mask[ids,4:],1)
        h,j=np.unravel_index(ex.argmax(),ex.shape)
        for sample,(t,u) in zip(row['samples'][2*i:2*i+2],[(ids[0],0),(ids[h],j)]):
            r=mask[t,4+u];v=mask[t,:4]
            for name,val in dict(t=t,site=r,x=z[t-1:t+1],visible=v,seen=z[t+1,v],prob=P[t],opts=O[t],peers=E[t,r],target=z[t+1,r],pred=pred[t,:,r],pick=act[t,:,r],true=true[t,r],isolated=ib[t,r],other=io[t,r]).items():eq(sample[name],val)
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([615,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,4)):
    for j in range(12):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
