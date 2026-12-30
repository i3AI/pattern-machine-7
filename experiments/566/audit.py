from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-9)
def fit(u,v):return np.linalg.solve(u.T@u+1.1*np.eye(u.shape[1]),u.T@v)
for r in rows:
    n=r['n'];m=n+n//2
    x,y,f,i,s,u,v,q=world(r['seed'],n,r['family'])
    assert ((i>=n)==((np.arange(len(i))>=12*n)&(np.arange(len(i))<16*n))).all()
    U=u*s[:,None];V=v*s[:,None]
    order=np.argsort(i,kind='stable')
    early=np.zeros_like(U)
    for ids in np.split(order,np.cumsum(np.bincount(i))[:-1]):
        early[ids[1:]]=U[ids[:-1]].cumsum(0)/(np.arange(1,len(ids))[:,None]+1.1)
    for step,t in enumerate(np.cumsum([n]*12+[n//2]*8+[n]*4),1):
        seen=np.where(i[:t-7]<n)[0]
        X=early[seen];Y=V[seen]
        hist=np.zeros_like(x);direct=np.zeros_like(y)
        np.add.at(hist,i[:t],U[:t]);hist/=1.1+np.bincount(i[:t],minlength=m)[:,None]
        np.add.at(direct,i[seen],Y);direct/=1.1+np.bincount(i[seen],minlength=m)[:,None]
        assert not direct[n:].any()
        W=fit(X,Y);P=np.linalg.svd(W,full_matrices=False)[0]
        R=np.linalg.svd(X,full_matrices=False)[2][:8].T
        B=[a@fit(X@a,Y) for a in [P,R,f]]
        eq(B[0],W)
        for b,h in enumerate([np.arange(n),np.arange(n,m)]):
            z=hist[h];p=np.array([z@a for a in B]+[z@W,direct[h],np.roll(z@W,-1,0),x[h]@fit(x[i[seen]],Y)])
            truth=q@y[h].T
            proj=q@p.transpose(0,2,1)
            choices=abs(proj).argmax(-1)
            sign=np.where(np.take_along_axis(proj,choices[...,None],-1)[...,0]<0,-1,1)
            rg=abs(truth).max(1)-sign*truth[np.arange(128),choices]
            eq(r['cost'][step-1][b],[rg.mean(1),np.square(p-y[h]).mean((1,2))])
            if (step,b) in [(20,1),(24,0)]:
                for e,l in zip([a for a in r['examples'] if a['step']==step],[0,rg[0].argmax()]):
                    a=choices[:,l];d=sign[:,l,None];pos=a[0]
                    for key,val in dict(choices=(a+1)*d[:,0],pred=p[np.arange(7),a]*d,truth=y[h[a]]*d,fast=z[pos],early=x[h[pos]],observed=U[np.where(i[:t]==h[pos])[0][-1]],q=q[l],out=p[:,pos],target=y[h[pos]],broken=z[(pos+1)%len(h)],best=abs(truth[l]).max()).items():eq(e[key],val)
                    eq(np.linalg.norm(e['code']),np.linalg.norm(z[pos]@P))
    assert r['win']==[r['cost'][19][1][0][0]<r['cost'][19][1][0][a] for a in (4,2,1)]
draw=np.random.default_rng([566,2]).choice(12,(50000,12))
for i,st in enumerate(stats):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),st['cost'])
    for z,(t,b) in enumerate([(11,0),(19,0),(23,0),(12,1),(15,1),(19,1)]):
        for h,j in enumerate([0,1,3,6]):
            d=a[:,t,b]-a[:,t,b,:,j,None]
            lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
            eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),st['effects'][z][h])
print('Independent histories, withheld signals, decisions, examples and paired estimates verified')
