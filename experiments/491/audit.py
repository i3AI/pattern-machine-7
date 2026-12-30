from run import *
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-8)
def align(data,t,ref):
    x,u,o,y=data
    F=np.array([u[:t][np.isfinite(v)].T@v[np.isfinite(v)]/max(1,np.isfinite(v).sum()) for v in y[:t].T])
    if ref is None or t==0:return F,I
    d=np.sum((ref[:,None]-F[None])**2,axis=2)
    return F,perms[d[I,perms].sum(1).argmin()]
def train(data,t,p):
    x,u,o,y=(z[:t] for z in data)
    x=x[:,p];o=o[:,p];y=y[:,p]
    return np.column_stack([np.ones(t),x,u,*[x*f[:,None] for f in u.T],o]),y
def verify(k,row):
    phases,p,Q,T,tar,eps,(M,R,s)=world(k)
    assert len(U)==112==len(set(map(tuple,U)))
    eq((U!=0).sum(1),2);eq((U**2).sum(1),1)
    for a in phases:
        assert ((a[0]!=0).sum(1)==6).all() and (np.isfinite(a[-1]).sum(1)==6).all()
        eq((a[1]!=0).sum(1),1)
    z=.68*s+.12*s[:,I-1]
    y=np.stack([z+M@u+.55*s@np.tensordot(u,R,axes=1).T for u in U],1)
    eq(y,T);eq(tar,row['goals'])
    ids=np.arange(len(s));g=y[ids,tar]
    err=np.sum((eps[:,None]+y-g[:,None])**2,2)
    eq(err.mean(),row['random']);eq((eps**2).sum(1).mean(),row['oracle'])
    F=None;h=[[] for _ in range(3)]
    for record in row['rows']:
        i=record['phase'];t=record['t'];layout=[I,p,I][i]
        raw,mapping=align(phases[i],t,F)
        if i==0:F=raw
        eq(raw,record['response']);eq(mapping,record['alignment'])
        eq(record['correct'],np.mean(layout[mapping]==I))
        cmd=np.array(record['selected']);loss=err[ids,cmd]
        eq(loss.mean(1),record['loss']);eq((cmd==tar).mean(1),record['accuracy'])
        eq(100*(err.mean()-loss.mean(1))/(err.mean()-row['oracle']),record['score'])
        eq(cmd[6],np.zeros(len(s)))
        wlist=[mapping,np.argsort(layout),I]
        blocks=[train(phases[i],t,w) for w in wlist]
        # Refit from original examples after changing coordinates rather than transporting moments.
        for j in ([0,1,2,3,4,5,6] if k<2 else [0,3]):
            zidx=[0,1,2,2,2,0,2][j];w=wlist[zidx];d=[81,81,81,81,89,17,9][j]
            A,B=[np.vstack(q) for q in zip(*(([] if j==3 else h[zidx])+[blocks[zidx]]))]
            coef=[]
            for v in B.T:
                m=np.isfinite(v);a=A[m,:d]
                coef.append(np.linalg.solve(a.T@a+np.eye(d),a.T@v[m]))
            o,x=Q[:,:,layout[w]]
            X=np.column_stack([np.ones(len(x)),x,np.zeros((len(x),72)),o])
            W=np.array(coef)
            base=X[:,:d]@W.T
            one=[]
            for col in I:
                X[:,9:81]=0;X[:,9+col]=1;X[:,17+8*col:25+8*col]=x
                one.append(X[:,:d]@W.T-base)
            pred=base[:,None]+np.einsum('ibq,ji->bjq',np.array(one),U)
            pred=pred[:,:,np.argsort(layout[w])]
            eq(((pred-y)**2).mean(),record['forecast'][j])
            choice=np.sum((pred-g[:,None])**2,2).argmin(1)
            eq(choice,cmd[j])
            for e in record['samples']:
                ix=e['i'];act=choice[ix]
                eq(e['forecast'][j],pred[ix,act,layout]);eq(e['actual'][j],(y[ix,act]+eps[ix])[layout]);eq(e['goal'],g[ix,layout]);eq(e['x'],Q[1,ix,layout])
        if t==schedule[i][-1]:
            for a,b in zip(h,blocks):a.append(b)
perms=np.array(list(itertools.permutations(range(8))))
if __name__=='__main__':
    rows=json.loads((here/'results.json').read_text())
    stats=json.loads((here/'estimates.json').read_text())
    for k,r in enumerate(rows):verify(k,r)
    z=np.array([[t['score'] for t in r['rows']] for r in rows])
    weights=np.array([np.bincount(v,minlength=24) for v in np.random.default_rng([491,2]).integers(0,24,(50000,24))])/24
    for key,a in [('delta',z[:,:,:1]-z),('retained',z[:,-1]-z[:,0]),('opportunity',z[:,:,1]-z[:,:,3])]:
        lo,hi=np.percentile(weights@a.reshape(24,-1),[2.5,97.5],axis=0)
        eq(stats[key],np.stack([a.mean(0),lo.reshape(a.shape[1:]),hi.reshape(a.shape[1:]),(a>0).sum(0),a.min(0)],-1))
    print('complete assignment enumeration, independently refitted models, intervention outcomes and intervals verified')
