from run import *
def check(x,y):np.testing.assert_allclose(x,y,rtol=1e-8,atol=1e-9)
rows=json.loads((here/'results.json').read_text())
digits=np.array(list(itertools.product(range(4),repeat=4)))
def verify(m,n,b,inputs):
    M,T,L,u,q,mask,target,noise=inputs
    B=m.base.s.B[n]
    x=np.where(mask,q@L.T,0)
    z=q[:,None]
    g=q.copy()
    idx=np.arange(32)
    for j in range(4):
        act=u[digits[:,j]]
        effect=.55*np.tensordot(act,T,axes=1)
        z=.68*z+.12*np.roll(z,1,2)+act@M.T+np.einsum('aij,baj->bai',effect,z)+noise[:,j,None]
        g=.68*g+.12*np.roll(g,1,1)+act[target]@M.T+np.einsum('bij,bj->bi',effect[target],g)
    cost=((z-g[:,None])**2).sum(2)
    goal=g@L.T
    num=m.base.i//1024-2
    prior=(m.base.loss[:,n]+1e-8)**-4
    base=(m.base.W[n]*prior[0]+m.base.R[n]*prior[1])/prior.sum()
    pool=np.stack([base,*m.bank[:num,n]])
    w=np.exp(-8*np.log(m.err[0,:num+1,n]+1e-8));w/=w.sum()
    check(b['w'],w);check(b['commands'],u)
    eq=pool.sum(0)/len(pool)
    shift=sum(v*pool[(i+1)%len(pool)] for i,v in enumerate(w))
    mix=sum(v*p for p,v in zip(pool,w))
    params=np.concatenate([np.stack([eq,shift,mix]),pool])
    # Build homogeneous affine matrices from basis probes of the original features.
    state=np.vstack([np.eye(8),np.zeros(8)])
    feat=np.stack([np.column_stack([np.ones(9),state,np.tile(a,(9,1)),np.outer(a,np.ones(8)).reshape(-1)*np.tile(state,(1,8))]) for a in u])
    val=feat@params[:,None].swapaxes(2,3)
    val[:,:,:8]-=val[:,:,8:9]
    mat=np.zeros((*val.shape[:3],9));mat[:,:,:,:8]=val;mat[:,:,8,8]=1
    v=mat[:,digits[:,0]]
    for j in range(1,4):v=v@mat[:,digits[:,j]]
    y=np.einsum('bi,paij->pbaj',np.column_stack([x@B,np.ones(32)]),v[:,:,:,:8]@B.T)
    err=((y-goal[:,None])**2).sum(-1)
    er=np.stack([err[3],*err[:3],np.einsum('p,pba->ba',w,err[3:])])
    pred=np.stack([y[3],*y[:3],np.einsum('p,pbai->bai',w,y[3:])])
    choice=er.argmin(2)
    check(choice,b['choice'])
    losses=cost[idx,choice]
    avg=np.r_[losses.mean(1),cost.mean(),cost[idx,target].mean()]
    check(avg,b['cost']);check(100*(avg[-2]-avg[:5])/(avg[-2]-avg[-1]),b['score'])
    for s,i in zip(b['samples'],[0,int((losses[3]-losses[0]).argmax())]):
        for key,v in [('x',x[i]),('goal',goal[i]),('target',target[i]),('choice',choice[:,i]),('actual',z[i,choice[:,i]]@L.T),('pred',pred[np.arange(5),i,choice[:,i]]),('loss',losses[:,i])]:
            check(s[key],v)
for l,(m,j,t,data) in enumerate(stream()):
    for n,r in enumerate(rows):
        k=n%24
        verify(m,n,r['blocks'][l],probes(k,j,n//24,data[k]))
    print(j,t,flush=True)
idx=np.random.default_rng([498,3]).integers(0,24,(50000,24))
for p,z in zip([[1,2],[0],[1],[2]],json.loads((here/'estimates.json').read_text())):
    c=np.array([np.mean([b['score'] for i,b in enumerate(r['blocks']) if i%3 in p],0) for r in rows]).reshape(2,24,5)
    check(c.mean(1),z['score'])
    for j in (0,1,2,4):
        d=(c[:,:,3]-c[:,:,j])*(1 if j!=4 else -1)
        for i,a in enumerate([*d,d[0]-d[1]]):
            check([a.mean(),*np.percentile(a[idx].mean(1),[2.5,97.5]),(a>0).sum(),a.min(),a.argmin()],z['effects'][i][j])
print('verified physical routes, all mixture and persistent choices via basis probes, scores, examples and intervals')
