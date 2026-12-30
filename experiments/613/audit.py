from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def features(x,m):
    return np.concatenate((x,np.einsum('...i,...j->...ji',x,m).reshape(*x.shape[:-1],32)),-1)
def fit(a,b):
    a=a.reshape(-1,40);b=b.reshape(-1,8)
    return np.linalg.solve(np.eye(40)+a.T@a,a.T@b)
old=json.load(open(here.parent/'605'/'results.json'))
def links(z):
    n=len(z)-1;out=[]
    a=z[:-1];b=z[1:];prod=np.einsum('tsi,tsj->tsij',a,b).reshape(n,8,64)
    l=np.zeros_like(prod);l[4:]=np.mean([prod[i:n-4+i] for i in range(4)],0)
    idx=np.arange(8)
    link=np.zeros((n,5,8,8));link[:,3]=1/8;link[:,4]=np.eye(8)
    link[:,2]=sum(np.roll(np.eye(8),i,1) for i in range(4))/4
    risk=np.zeros((8,8));loss=[];excess=[]
    for t in range(128,n,64):
        m=l[4:t].reshape(-1,64);U=np.linalg.svd(m.T@m)[0][:,:4]
        left=max(t-512,4);D=l[left:t+64]@U
        W=fit(features(a[left:t],D[:-64]),b[left:t])
        v=features(np.broadcast_to(a[t:t+64,:,None],(64,8,8,8)),np.broadcast_to(D[-64:,None],(64,8,8,4)))@W
        se=np.mean((v-b[t:t+64,:,None])**2,3)
        C=l[t:t+64]@np.linalg.eigh(m.T@m)[1][:,-4:]
        dist=((C[:,:,None]-C[:,None])**2).sum(-1)
        eq(dist,((D[-64:,:,None]-D[-64:,None])**2).sum(-1))
        for h in range(64):
            ctx=D[-64+h]
            for j,score in enumerate((risk,dist[h])):
                rank=score.copy();np.fill_diagonal(rank,-1)
                link[t+h,j,idx[:,None],np.argsort(rank,axis=1,kind='stable')[:,:4]]=.25
            risk=risk*.95+se[h]
    return link[:,0]>0
def rebuild(z,kind):
    n=6 if kind==1 else 1;G=np.tile(np.eye(8),(6,1,1));H=np.zeros_like(G)
    past=np.full((8,6),6);D={};log=np.zeros(7)
    for t,x in enumerate(z[:-1]):
        active=list(range(n))+[6,7];y=z[t+1]
        o=np.zeros((8,8,8));o[:n]=x@np.linalg.solve(G[:n],H[:n])
        o[6]=x;o[7]=2*x-z[max(t-1,0)]
        keys=[[tuple(p[6-i:]) for p in past] for i in range(7)]
        counts=np.array([[D.setdefault(key,np.zeros(8)) for key in group] for group in keys])
        ref=counts.copy()
        counts[:,:,active]+=1/len(active)
        p=counts/counts.sum(-1,keepdims=True)
        prob=np.average(p,axis=0,weights=np.exp(log-log.max()))
        # Reproduce the exact summation order as well, for decisions at zero.
        alpha=np.zeros(8);alpha[active]=1/len(active)
        p=(ref+alpha)/(ref.sum(2,keepdims=True)+1)
        w=np.exp(log-log.max());w/=w.sum()
        exact=np.einsum('a,aij->ij',w,p)
        assert np.max(abs(prob-exact))<1e-12
        prob=exact
        err=np.sum((o[active]-y)**2,2)
        win=np.array(active)[err.argmin(0)]
        yield np.einsum("jk,kjd->jd",prob,o),o,prob,win,n
        for i in range(n):
            use=win==i if kind!=2 else np.ones(8,bool)
            G[i]+=x[use].T@x[use];H[i]+=x[use].T@y[use]
        log=.99*log+np.log(p[:,np.arange(8),win]).mean(1)
        for keys0 in keys:
            for key,w in zip(keys0,win):D[key][w]+=1
        past=np.column_stack([past[:,1:],win])
        if t%8==0:errors=[]
        errors.append(err)
        if t%8==7 and kind==0 and n<6:
            mask=np.sum(errors,0).min(0)>np.sum(z[t-6:t+2]**2,(0,2))
            if mask.any():
                a=z[t-7:t+1,mask].reshape(-1,8);b=z[t-6:t+2,mask].reshape(-1,8)
                G[n]+=a.T@a;H[n]+=a.T@b;n+=1
for k,row in enumerate(rows):
    x,q,_,_=src.source(k);v,_,qq=other.world(k)
    for m,(z,u) in enumerate([(x,q),(v,qq)]):
        n=len(u);rng=np.random.default_rng([612,k,m]);order=np.array([rng.permutation(8) for _ in u])
        E=links(z if m else np.vstack([z,z[-1:]]))[:n]
        t=np.arange(192,n);vis=order[t,:4];hid=order[t,4:]
        forecasts=[];info=[]
        for kind in range(3):
            base,o,prob,win,count=map(np.stack,zip(*rebuild(z,kind)))
            if not kind:eq(count,row['counts'][m])
            delta=z[1:]-base
            offer=np.einsum('tjk,tkid->tijd',np.eye(8)[win]-prob,o)
            put=np.stack([offer,np.broadcast_to(delta[:,None],offer.shape)],1)
            gain=np.zeros(put.shape[:-1]);num=den=0
            for h in range(n):
                gain[h]=np.clip(num/(den+1e-8),0,1)
                num=.95*num+(put[h]*delta[h][:,None,:]).sum(-1)
                den=.95*den+np.sum(put[h]**2,-1)
            def take(a):return a[t[:,None,None],np.arange(8)[None,:,None],vis[:,None,:]]
            mask=take(E)
            def update(a):return base[t]+(a*mask[...,None]).sum(2)/mask.sum(2).clip(1)[...,None]
            msg=take(offer);w=take(gain[:,0])[...,None]
            forecasts.extend([update(msg*w),base[t]])
            if kind==0:forecasts.extend([base[t]+(msg*w).mean(2),update(msg[:,:,[3,0,1,2]]*w),update(take(put[:,1])*take(gain[:,1])[...,None])])
            info.append((o,prob,win,count,gain[:,0]))
        p=np.stack(forecasts,1);truth=z[1:]
        true=(u[t]@truth[t,...,None])[...,0];act=(u[t,None]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)[:,None]-true[np.arange(len(t))[:,None,None],np.arange(8),act]
        se=((p-truth[t,None])**2).mean(-1)
        loss=np.stack([a[np.arange(len(t))[:,None],:,hid].mean(1) for a in (se,reg)],1)
        loss=np.concatenate((loss,np.array(loaded[k]['loss'][m])[:,:,:2]),2)
        eq(loss,row['loss'][m])
        if not m:
            groups=[[i-192 for block in range(5,12) if (2 if block%2 else (block//2+k)%2)==j%3 for i in range(block*192,block*192+(191 if j<3 else 16))] for j in range(6)]
        else:groups=[list(range(l-192,r-192)) for l,r in [(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072)]]
        for j,ids in list(enumerate(groups,6*m))+[(11+m,list(range(320,576)))]:
            eq(loss[ids].mean(0),row['cost'][j])
            worst=np.take_along_axis(se[ids,0]-se[ids,1],hid[ids],1)
            a,i=np.unravel_index(worst.argmax(),worst.shape)
            for ex,(l,o) in zip(row['samples'][2*j:2*j+2],[(ids[0],0),(ids[a],i)]):
                r=hid[l,o];h=t[l]
                for name,val in dict(t=h,site=r,x=z[h-1:h+1],target=truth[h,r],pred=p[l,:,r],visible=vis[l],seen=truth[h,vis[l]],peers=E[h,r],pick=act[l,:,r],true=true[l,r]).items():eq(ex[name],val)
                for f,(opts,prob,win,count,ga) in zip(ex['gates'],info):
                    for name,val in dict(opts=opts[h,:,r],prob=prob[h,r],n=count[h],gain=ga[h,r],win=win[h,vis[l]]).items():eq(f[name],val)
            for f,(opts,prob,win,count,ga) in zip(row['diagnosis'][j],info):
                ticks=t[ids];best=opts[ticks[:,None],win[ticks],np.arange(8)]
                eq(f['best'],((best-truth[ticks])**2).mean());eq(f['wins'],np.bincount(win[ticks].flatten(),minlength=8));eq(f['mass'],prob[ticks].mean((0,1)))
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([613,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,5,9)):
    for j in range(13):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
