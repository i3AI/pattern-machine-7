from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def features(x,m):
    return np.concatenate((x,np.einsum('...i,...j->...ji',x,m).reshape(*x.shape[:-1],32)),-1)
def fit(a,b):
    a=a.reshape(-1,40);b=b.reshape(-1,8)
    return np.linalg.solve(np.eye(40)+a.T@a,a.T@b)
old=json.load(open(here.parent/'605'/'results.json'))
def check(z,base):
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
        for h in range(64):
            ctx=D[-64+h]
            for j,score in enumerate((risk,np.linalg.norm(ctx[None]-ctx[:,None],axis=2))):
                rank=score.copy();np.fill_diagonal(rank,-1)
                link[t+h,j,idx[:,None],np.argsort(rank,axis=1,kind='stable')[:,:4]]=.25
            risk=risk*.95+se[h]
        if t<192:continue
        r=max(128,left)
        messages=link[r:t+64]@D[r-left:,None]
        u=features(np.broadcast_to(a[r:t+64,None],(t+64-r,5,8,8)),messages)
        mis=features(a[r:t+64],messages[:,0][:,(idx+1)%8])
        goal=b[r:t]-base[r:t]
        corrections=[F[-64:]@fit(F[:-64],goal) for F in (u[:,0],u[:,3],u[:,4],mis)]
        corrections.append(u[-64:,0]@fit(u[:-64,0],b[r:t])-base[t:t+64])
        out.append((np.stack(corrections,1),link[t:t+64,0],messages[-64:,0]))
    return tuple(map(np.concatenate,zip(*out)))
for k,row in enumerate(rows):
    x,q,G,H=src.source(k);v,_,qq=other.world(k)
    for mode,(z,u) in enumerate([(x,q),(v,qq)]):
        orig=np.array([p[0] for p,*_ in src.stream(z,G,H)])
        early=np.mean((orig-z[1:])**2,(1,2));eq(early[:960],row['early'][mode])
        if mode==0:eq(early,np.array(old[k]['loss'])[:,0,0])
        m=len(orig)-960
        d,e,c=check(z[768:] if mode else np.vstack([z[768:],z[-1:]]),orig[768:] if mode else np.vstack([orig[768:],orig[-1:]]))
        d=d[:m];b=orig[960:];y=z[961:]
        wt=[]
        for i in range(m):
            j=slice(max(0,i-16),i)
            D=d[j].transpose(1,0,2,3).reshape(5,-1)
            wt.append(np.clip((D@(y[j]-b[j]).flatten())/((D*D).sum(1)+1e-9),0,1))
        wt=np.stack(wt);eq(wt,row['weights'][mode])
        corr=d*wt[...,None,None]+b[:,None]
        p=np.stack([corr[:,0],b,b+d[:,0],b+d[:,4],corr[:,4],corr[:,1],corr[:,2],corr[:,3],z[960:-1]],1)
        true=(u[960:]@y[...,None])[...,0];pick=(u[960:,None]@p[...,None])[...,0].argmax(-1)
        reg=true.max(-1)[:,None]-true[np.arange(m)[:,None,None],np.arange(8),pick]
        err=((p-y[:,None])**2).mean(-1);loss=np.stack([err.mean(2),reg.mean(2)],1)
        eq(loss,row['loss'][mode])
        if not mode:
            groups=[[i-960 for block in range(5,12) if (2 if block%2 else (block//2+k)%2)==n%3 for i in range(block*192,block*192+(191 if n<3 else 16))] for n in range(6)]
        else:groups=[list(range(l-960,r-960)) for l,r in [(960,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3072)]]
        for n,g in enumerate(groups,6*mode):
            eq(loss[g].mean(0),row['cost'][n]);eq(wt[g].mean(0),row['means'][n])
            h,j=np.unravel_index((err[g,0]-err[g,1]).argmax(),(len(g),8))
            for ex,(r,i) in zip(row['samples'][2*n:2*n+2],[(g[0],0),(g[h],j)]):
                t=r+960
                for key,val in dict(t=t,site=i,x=z[t-4:t+1],target=y[r,i],pred=p[r,:,i],gate=wt[r],peers=e[r,i],corr=d[r,:,i],pick=pick[r,:,i],true=true[r,i]).items():eq(ex[key],val)
                eq(np.sort(abs(c[r])),np.sort(np.abs(ex['code'])))
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([611,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,4)):
    for j in range(11):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
