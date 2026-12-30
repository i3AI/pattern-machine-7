from run import *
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
ref=json.load(open(here.parent/'615'/'results.json'))
def independent(z,perm):
    for b,o in replay(z,perm):yield np.einsum('ij,ijd->id',b,o),o
def solve(f,y,slot):
    n=f.shape[-1];g=np.tile(np.eye(n),(np.max(slot)+1,8,1,1))
    w=np.zeros((*g.shape[:-1],8));idx=np.arange(8)
    for a,b,c in zip(f,y,slot):
        v=g[c,idx];u=w[c,idx];p=(a[:,None]@u)[:,0]
        yield p
        r=(v@a[...,None])[...,0];m=r/(1+(a*r).sum(1,keepdims=True))
        g[c,idx]-=m[:,:,None]*r[:,None];w[c,idx]+=m[:,:,None]*(b-p)[:,None]
for k,row in enumerate(rows):
    eq(row['quick'],np.array(ref[k]['loss'])[:,:,:2])
    z,q,mask,perm=source(k)
    t=np.arange(4,len(z)-4,4)
    if k in (0,11):
        h=2688;other=z.copy();other[h+1:]*=-2
        eq(models(other[:h+5],perm,mask[:h+4])[0][-1],models(z[:h+5],perm,mask[:h+4])[0][-1])
    f,o=map(np.stack,zip(*independent(z,perm)))
    y=z[1:].reshape(-1,4,8,8).mean(1);b=f.reshape(-1,4,8,8).mean(1)
    u,r=[np.stack([v for v,a in independent(s,perm)]) for s in (b,y)]
    win=((o[t-1]-z[t,:,None])**2).sum(-1).argmin(2)
    wide=np.stack([z[np.maximum(0,t-i)] for i in range(7,-1,-1)],2).reshape(len(t),8,64)
    p=np.stack([np.stack(list(solve(v,y[1:],win if j==3 else win*0))) for j,v in enumerate([u,r,b[:-1],y[:-1],wide])]+[y[:-1]],1)
    target=y[1:]
    true=(q[t]@target[...,None])[...,0];act=(q[t,None]@p[...,None])[...,0].argmax(-1)
    reg=true.max(-1)[:,None]-true[np.arange(len(t))[:,None,None],np.arange(8),act]
    err=((p-target[:,None])**2).mean(3)
    loss=np.stack([err.mean(2),reg.mean(2)],1);eq(loss,row['loss'])
    groups=[[] for _ in range(8)]
    for i,h in enumerate(t):
        if 512<=h<1532:groups[0].append(i)
        if 2691<=h<=4220:groups[1].append(i)
        for block in range(12):
            start=192*block+(1536 if block<6 else 3073)
            if start<=h-3 and h+4<start+192:
                j=2+(2 if block%2 else (block//2+k)%2)
                groups[j].append(i)
                if block>=6:groups[j+3].append(i)
    for j,g in enumerate(groups):
        eq(loss[g].mean(0),row['cost'][j]);a,v=np.unravel_index((err[g,0]-err[g,1]).argmax(),(len(g),8))
        for e,(i,l) in zip(row['samples'][2*j:2*j+2],[(g[0],0),(g[a],v)]):
            h=t[i]
            for name,val in dict(t=h,site=l,x=z[h-7:h+1,l],lower=f[h-4:h,l],state=b[i,l],upper=u[i,l],raw=r[i,l],winner=win[i,l],future=z[h+1:h+5,l],target=target[i,l],pred=p[i,:,l],pick=act[i,:,l],true=true[i,l]).items():eq(e[name],val)
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([616,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,2)):
    for j in range(8):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
