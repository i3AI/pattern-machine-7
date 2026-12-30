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
    f=old.world(k).reshape(-1,3,28,28)-.5
    grid=np.arange(196);i=grid//14;j=grid%14
    def extract(a,w,offsets):
        d=a.shape[-1]
        return np.stack([a[..., (w*i+m)%d,(w*j+n)%d] for m,n in offsets],-1)
    x=extract(f[:,:2],2,[(m,n) for m in range(-1,3) for n in range(-1,3) if not(m in (-1,2) and n in (-1,2))]).transpose(0,2,1,3)
    y=extract(f[:,2],2,[(0,0),(0,1),(1,0),(1,1)])
    b=y.mean(-1).reshape(-1,14,14);b[256:]=b[256:,:,np.arange(14)-4]
    def coarse(q):return extract(q,1,[(m,n) for m in [-1,0,1] for n in [-1,0,1]])
    z=coarse(b);W=solve(z[:128].reshape(-1,9),y[:128].reshape(-1,4))
    dec=z@W;bad=coarse(b[:,:,np.arange(14)-5])@W
    rng=np.random.default_rng([594,k]);perm=np.array([rng.permutation(196) for _ in range(384)])
    R=np.stack([np.linalg.qr(rng.normal(size=(12,8)))[0] for j in range(2)])
    seen=[[] for j in range(6)];loss=[];rates=[]
    for t in range(0,384,8):
        if t>=128:
            out=[]
            for j0 in range(6):
                ids=np.vstack(seen[j0])[-8192:];s,a=ids.T
                target=[dec,dec,y,bad,z,y][j0][s,a]
                if j0 in (0,1,3):
                    ok=(s<128)|np.any(perm[s,:8]==a[:,None],1)
                    target[ok]=y[s[ok],a[ok]]
                p=replay(x[s,a],target,R,x[t:t+8].reshape(-1,2,12))[0]
                out.append((p@W if j0==4 else p).reshape(8,196,4))
            out=np.stack(out+[tile(f[t:t+8,1])],1).clip(-.5,.5)
        for l in range(t,t+8):
            a=perm[l,:8];hold=perm[l,8:];ok=True
            if l>=128:
                p=out[l-t]
                ok=np.mean((dec[l,a]-y[l,a])**2)<np.mean((p[0,a]-y[l,a])**2)
                eq(ok,r['accept'][l-128]);eq(np.mean((dec[l,hold]-y[l,hold])**2),r['teacher'][l-128])
                loss.append(np.mean((p[:,hold]-y[l,hold])**2,(1,2)))
                for e in r['samples']:
                    if e['t']==l:
                        eq(tile(np.array(e['out']))-.5,p);eq(e['mask'],a);eq(e['coarse'],b[l]+.5);eq(e['target'],f[l,2]+.5);eq(e['input'],f[l,:2]+.5);eq(tile(np.array(e['decoded']))[0],dec[l]+.5)
            for j0 in range(6):
                u=a if l>=128 and (j0==2 or (j0==0 and not ok)) else perm[l]
                seen[j0].append(np.column_stack([np.full(len(u),l),u]))
    eq(loss,r['loss'])
    for j0,g in enumerate(groups(k)):
        eq(np.array(loss)[g].mean(0),r['cost'][j0]);eq(np.array(r['accept'])[g].mean(),r['rates'][j0])
draws=np.random.default_rng([594,2]).integers(0,12,(50000,12))
for i in range(1):
    a=np.array([r['cost'] for r in rows[i*12:i*12+12]])
    eq(a.mean(0),stats[i]['cost'])
    for j,ref in enumerate([0,5,2]):
        diff=a-a[:,:,[ref]]
        for m in range(4):
            z=diff[:,m];l,h=np.quantile(z[draws].mean(1),[.025,.975],axis=0)
            eq(np.column_stack([z.mean(0),l,h,(z>0).sum(0),z.min(0),z.argmin(0)]),stats[i]['effects'][j][m])
print('all verified')
