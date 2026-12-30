from run import *
rows=json.loads((here/'results.json').read_text());stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-7)
def lift(x):
    u,v=x[...,0,:],x[...,1,:]
    return np.concatenate([u,v,np.einsum('...i,...j->...ij',u,v).reshape(u.shape[:-1]+(u.shape[-1]**2,))],-1)
def solve(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def replay(x,y,R,test,mode=0):
    comp=[];train=[]
    for j in range(2):
        if mode in [1,3]:P=np.eye(12)[:,:12 if mode==1 else 4]
        else:
            b=x[:,1-j]@R[1-j]
            if mode==2:b=np.roll(b,1,axis=0);b[0]=0
            target=np.einsum('bi,bj->bij',y,b).reshape(len(x),-1)
            P=np.linalg.svd(solve(x[:,j],target),full_matrices=False)[0][:,:4]
        comp.append(test[:,j]@P);train.append(x[-512:,j]@P)
    h=np.stack(comp,axis=1)
    return lift(h)@solve(lift(np.stack(train,axis=1)),y[-512:]),h
for k,r in enumerate(rows):
    x,y,R,v,c,h=world(k)
    f=np.zeros_like(x);a=np.c_[x,np.ones(N)]
    z=np.stack([a[:-1],a[1:]],1)
    for t in range(512,N,512):
        f[t:t+512]=replay(z[:t-1],x[2:t+1],R[0],z[t-1:t+511])[0]
    slow=[]
    for raw in (f,x):
        avg=sum(raw[i:i+N-3] for i in range(4))/4
        b=np.c_[avg,np.ones(len(avg))]
        w=np.stack([b[:-4],b[4:]],1)
        q=np.zeros_like(x)
        for j in range(2048,N,512):
            i=np.arange(519,j-9+1);last=min(N,j+520)
            q[j+8:last]=replay(w[i-7],x[i+9],R[1],w[j-7:last-15])[0]
        slow.append(q)
    t=np.arange(4096,N-1)
    out=[];weights=[]
    for signal in [slow[0],np.roll(slow[0],32,0),slow[1]]:
        diff=signal[:-1]-f[:-1];res=x[1:]-f[:-1]
        def rolling(v):
            b=np.r_[0.,np.cumsum(v.sum(1))]
            return b[t]-b[t-16]
        a=np.clip(rolling(diff*res)/(rolling(diff*diff)+1e-9),0,1)
        out.append(f[t]+a[:,None]*diff[t]);weights.append(a)
    w=np.stack(weights,1)
    p=np.stack([out[0],f[t],slow[0][t],(f[t]+slow[0][t])/2,out[1],out[2],x[t],y[t+1]],1)
    scores=np.einsum('bmd,bad->bma',p,v[t])
    ids=scores.argmax(2);eq(ids,r['chosen'])
    regret=scores[:,-1].max(1)[:,None]-scores[np.arange(len(t))[:,None],-1,ids]
    loss=np.stack([np.mean((p-y[t+1,None])**2,2),regret],1)
    eq(loss,r['loss'])
    for i,g in enumerate(groups(c[t],h[t])):
        eq(loss[g].mean(0),r['cost'][2*i:2*i+2]);eq(w[g].mean(0),r['weights'][i])
    for e in r['samples']:
        j=e['t'];i=j-4096
        for key,val in dict(x=x[j-15:j+1],prior=[slow[0][j],slow[0][j-32],slow[1][j]],out=p[i],choices=ids[i],weights=w[i],regret=regret[i],goal=v[j],target=y[j+1],observed=x[j+1]).items():eq(e[key],val)
    if k in (0,11):
        alt=x.copy();alt[8193:]=0
        pp,ww,hh=decide(alt,R,t[:4097]);eq(pp,p[:4097,:7]);eq(ww,w[:4097])
draws=np.random.default_rng([595,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,1,5]):
        diff=a-a[:,:,[ref]]
        for m in range(14):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
