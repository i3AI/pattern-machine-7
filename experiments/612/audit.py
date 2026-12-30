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
        # Validate every selected similarity distance independently, including tied patches.
        from pm7.integrated.r610.continuous import network
        if t==192:replay=network(z)
        if t>=192:
            selected=next(replay)[1][:,1]>0
            eq(np.sort(dist[selected].reshape(64,8,4),axis=2),np.sort(dist,axis=2)[:,:,:4])
            link[t:t+64,1]=selected*.25
    return link>0
from pm7.integrated.r612.complete import revise
earlier=json.load(open(here.parent/'611'/'results.json'))
for k,row in enumerate(rows):
    x,q,G,H=src.source(k);v,g,qq=other.world(k)
    for m,(z,u) in enumerate([(x,q),(v,qq)]):
        n=len(u);rng=np.random.default_rng([612,k,m]);order=np.array([rng.permutation(8) for _ in u])
        E=links(z if m else np.vstack([z,z[-1:]]))
        rec=list(src.stream(z,G,H))
        b=np.array([p[0] for p,*_ in rec]);truth=z[1:];err=truth-b
        eq((err[:960]**2).mean((1,2)),earlier[k]['early'][m])
        eq((err[960:]**2).mean((1,2)),np.array(earlier[k]['loss'][m])[:,0,1])
        prob=np.array([a[3][0] for a in rec]);options=np.array([a[4] for a in rec]).transpose(0,2,1,3)
        win=np.sum((options-truth[:,:,None])**2,3).argmin(2)
        message=np.eye(5)[win]-prob
        abstract=np.einsum('tjk,tikd->tijd',message,options)
        offer=np.stack([abstract,np.broadcast_to(err[:,None],abstract.shape)],1)
        prior=np.zeros((2,8,8));power=prior.copy();A=[]
        for t in range(n):
            A.append(np.clip(prior/(power+1e-8),0,1))
            prior=.95*prior+np.einsum('mijd,id->mij',offer[t],err[t])
            power=.95*power+np.einsum('mijd,mijd->mij',offer[t],offer[t])
        A=np.array(A);t=np.arange(192,n);vis=order[t,:4];hid=order[t,4:]
        def sel(a,idx=vis):return a[t[:,None,None],np.arange(8)[None,:,None],idx[:,None,:]]
        mask=sel(E[:,0]);gate=sel(A[:,0]);change=sel(abstract)
        def mean(s,v):return (s[...,None]*v).sum(2)/s.sum(2).clip(1)[...,None]
        scaled=gate[...,None]*change
        known=sel(g[:,:,None]==g[:,None]) if m else sel(E[:,3])
        p=b[t,None]+np.stack([mean(mask,scaled),np.zeros_like(b[t]),scaled.mean(2),mean(sel(E[:,1]),scaled),mean(sel(E[:,2]),scaled),mean(mask,change),mean(mask,gate[...,None]*sel(abstract,vis[:,[3,0,1,2]])),mean(mask,sel(A[:,1])[...,None]*sel(offer[:,1])),mean(known,scaled)],1)
        for j in [0,320,767,768,len(t)-1]:
            h=t[j];bad=truth[h].copy();bad[hid[j]]=np.nan
            eq(revise(b[h],options[h].transpose(1,0,2),prob[h],bad,vis[j],A[h],E[h],g[h,:,None]==g[h,None] if m else E[h,3]),p[j])
        true=(u[t]@truth[t,...,None])[...,0];act=(u[t,None]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)[:,None]-true[np.arange(len(t))[:,None,None],np.arange(8),act]
        se=((p-truth[t,None])**2).mean(-1)
        loss=np.stack([a[np.arange(len(t))[:,None],:,hid].mean(1) for a in (se,reg)],1)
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
                for name,val in dict(t=h,site=r,x=z[h-1:h+1],target=truth[h,r],pred=p[l,:,r],visible=vis[l],seen=truth[h,vis[l]],gain=A[h,:,r],peers=E[h,0,r],prob=prob[h],opts=options[h].transpose(1,0,2),pick=act[l,:,r],true=true[l,r]).items():eq(ex[name],val)
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([612,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,8)):
    for j in range(13):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
