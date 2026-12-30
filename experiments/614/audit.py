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
for k,row in enumerate(rows):
    z,q,g,order,tags,perm=data(k)
    x,groups,Q=src.world(k)
    eq(g,groups);eq((q*z[1:,:,None]).sum(-1),(Q*x[1:,:,None]).sum(-1))
    rng=np.random.default_rng([612,k,1]);eq(order,[rng.permutation(8) for _ in q])
    prior,opts=map(np.stack,zip(*replay(z,perm)))
    T=np.zeros((8,8,8,8));R=np.zeros((8,8,3));S=np.zeros((8,8,3,8))
    verify=np.zeros((8,8));cost=np.zeros((8,8));idx=np.arange(8);loss=[];rate=[];best=[];worst=[]
    for t,(b,o) in enumerate(zip(prior,opts)):
        y=z[t+1];v,h=order[t,:4],order[t,4:]
        win=((o-y[:,None])**2).sum(-1).argmin(1)
        prob=np.eye(8)[win];labels=np.eye(3)[tags[t]]
        adj=np.argsort(np.where(np.eye(8),np.inf,cost),axis=1,kind='stable')[:,:3]
        if np.max(abs(np.take_along_axis(verify,adj,1)-np.sort(np.where(np.eye(8),np.inf,verify),axis=1)[:,:3]))>1e-8:raise AssertionError(t)
        edges=np.zeros((8,8),bool);edges[idx[:,None],adj]=True
        base=(b[...,None]*o).sum(1)
        change=np.einsum('rjs,rsd->rjd',((prob-b)[None,:,:,None]*norm(T)).sum(2),o)
        if t>=512:
            rel=g[t,:,None]==g[t]
            def avg(m,a):
                use=m[:,v]
                return np.einsum('ij,ijd->id',use,a)/use.sum(1,keepdims=True).clip(1)
            wrong=np.einsum('ijab,ja,ibd->ijd',norm(T[:,v]),(prob-b)[v[[3,0,1,2]]],o)
            ev=labels-(b[:,:,None]*norm(R)).sum(1)
            oracle=np.einsum('ijab,ja,ibd->ijd',norm(S[:,v]),ev[v],o)
            p=base+np.stack([avg(edges,change[:,v]),base*0,avg(edges,np.einsum('ja,iad->ijd',(prob-b)[v],o)),avg(edges,np.broadcast_to((y-base)[v],(8,4,8))),change[:,v].mean(1),avg(edges,wrong),avg(rel,change[:,v]),avg(rel,oracle)])
            if t%128==0:
                fake=y.copy();fake[h]=np.nan
                eq(revise(b,o,fake[v],v,T,edges,g[t]^1,(tags[t]+1)%3,R,S)[:6],p[:6])
            true=(q[t]@y[...,None])[...,0];act=(q[t]@p[...,None])[...,0].argmax(-1)
            err=((p[:,h]-y[h])**2).mean(2)
            reg=true[h].max(-1)-true[h,act[:,h]]
            loss.append([err.mean(1),reg.mean(1)])
            rate.append(rel[idx[:,None],adj].mean());best.append(np.mean((o[h,win[h]]-y[h])**2))
            worst.append(err[0]-err[1])
            for e in row['samples']:
                if e['t']==t:
                    i=e['site'];assert i in h
                    for key,val in dict(x=z[t-1:t+1],visible=v,seen=y[v],prob=b,opts=o,peers=edges[i],target=y[i],pred=p[:,i],pick=act[:,i],true=true[i],tables=T[i,v],group=g[t]).items():eq(e[key],val)
        verify=.95*verify+((change+(base-y)[:,None])**2).sum(-1)
        # Preserve original operation order for ties. Independently verify selected risk above.
        d=np.einsum("ij,ijd->id",b,o)-y
        update=np.einsum("js,ijsd->ijd",prob-b,norm(T)@o[:,None])
        cost=.95*cost+((d[:,None]+update)**2).sum(-1)
        T=.98*T+np.einsum('ia,jb->ijba',prob,prob)
        R=.98*R+prob[:,:,None]*labels[:,None]
        S=.98*S+np.einsum('ia,jb->ijba',prob,labels)
    eq(loss,row['loss'])
    for j,(l,r) in enumerate([(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072),(512,768)]):
        a=slice(l-512,r-512)
        for name,values in [('cost',loss),('rate',rate),('best',best)]:eq(np.mean(values[a],0),row[name][j])
        t,i=np.unravel_index(np.argmax(worst[a]),(r-l,4));e=row['samples'][2*j+1];eq([e['t'],e['site']],[l+t,order[l+t,4+i]])
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([614,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,7)):
    for j in range(6):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
