from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def features(x,m):
    return np.concatenate((x,np.einsum('...i,...j->...ji',x,m).reshape(*x.shape[:-1],32)),-1)
def fit(a,b):
    a=a.reshape(-1,40);b=b.reshape(-1,8)
    return np.linalg.solve(np.eye(40)+a.T@a,a.T@b)
for k,row in enumerate(rows):
    z,g,q=world(k);eq(g.sum(1),4);eq(g[:1024],g[2048:]);assert (g[0]!=g[1024]).sum()==4
    a=z[:-1];b=z[1:];prod=np.einsum('tsi,tsj->tsij',a,b).reshape(3072,8,64)
    l=np.zeros_like(prod);l[4:]=np.mean([prod[i:3068+i] for i in range(4)],0)
    idx=np.arange(8)
    link=np.zeros((3072,6,8,8));link[:,3]=1/8;link[:,4]=np.eye(8)
    link[:,2]=sum(np.roll(np.eye(8),i,1) for i in range(4))/4
    link[:,5]=(g[:,:,None]==g[:,None,:])*.25
    risk=np.zeros((8,8));loss=[];excess=[]
    for t in range(128,3072,64):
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
        u=features(np.broadcast_to(a[r:t+64,None],(t+64-r,6,8,8)),messages)
        p=np.stack([np.stack([u[-64:,j]@fit(u[:t-r+1-d,j],z[r+d:t+1]) for j in range(6)],1) for d in (1,3)],1)
        n=min(64,3069-t);p=p[:n]
        y=np.stack([z[t+d:t+d+n] for d in (1,3)],1)
        act=(q[t:t+n,None,None]@p[...,None])[...,0].argmax(-1);true=(q[t:t+n,None]@y[...,None])[...,0]
        reg=true.max(-1)[:,:,None]-true[np.arange(n)[:,None,None,None],np.arange(2)[:,None,None],idx,act]
        err=((p-y[:,:,None])**2).mean(-1);loss.extend(np.stack([err.mean(-1),reg.mean(-1)],2));excess.extend(err[:,0,0]-err[:,0,4])
        for e in row['samples']:
            i=e['t'];j=e['site'];h=i-t
            if 0<=h<n:
                for name,val in dict(x=z[i-4:i+1],target=y[h,:,j],pred=p[h,:,:,j],weights=link[i,:,j],true=true[h,:,j],pick=act[h,:,:,j]).items():eq(e[name],val)
                eq(np.sort(abs(np.array(e['local']))),np.sort(abs(D[h-64])))
                eq(np.array(e['weights'])@e['local'],e['code'])
    eq(loss,row['loss'])
    hit=((link[192:3069,:3]*link[192:3069,5:6]).sum((2,3))*16-8)/24
    eq(hit,row['hit'])
    for i,(a0,b0) in enumerate([(512,1024),(1024,1088),(1088,2048),(2048,2112),(2112,3069)]):
        sl=slice(a0-192,b0-192);eq(np.mean(loss[sl],0),row['cost'][i]);eq(hit[sl].mean(0),row['rate'][i])
        h,j=np.unravel_index(np.argmax(excess[sl]),(b0-a0,8));e=row['samples'][2*i+1];eq([e['t'],e['site']],[h+a0,j])
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([609,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,1,5)):
    for j in range(5):
        v=a[:,j]-a[:,j,...,c,None]
        lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
        eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix][j])
print('verified')
