from run import *
rows=json.loads((here/'results.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-8)
assert len(rows)==20
H,Y,A,S=[np.concatenate(v) for v in zip(*(setup(seed) for seed in range(43200,43220)))]
out=predict(H,Y,S)
check(out[:1,:526],predict(H[:1,:526],np.where(np.arange(526)[None,:,None]>=522,100,Y[:1,:526]),S[:1,:526]))
for k,row in enumerate(rows):
    seed=43200+k;assert row['seed']==seed
    i=k*2;s=prior.world(seed)[0]
    for j in (0,1):
        h=H[i+j];y=Y[i+j];p=out[i+j];m=[]
        check(h[2:],np.c_[s[j,:-2],s[j,1:-1]])
        check(y[:,:8],s[j]);check(y[:-3,8:16],sum(s[j,l:l+8189] for l in range(4))/4)
        check(y[:,16:],y[:,:16]**2)
        d=np.abs(np.diff(s[j],axis=0));check(A[i+j,1:-3],sum(d[l:l+8188] for l in range(4))/4)
        for t in range(4,8192):
            slot=S[i+j,t-4]
            if len(m)<512:m.append(t-4)
            elif slot<512:m[slot]=t-4
            if t%257 and t not in (4,515,516,4096,6144):continue
            dist=((h[m]-h[t])**2).sum(1)
            nearest=sorted(range(len(m)),key=dist.__getitem__)[:12]
            check(p[t,0],np.average(y[np.array(m)[nearest]],0,weights=np.exp(-dist[nearest]/2)))
            check(p[t,1],y[m].mean(0))
            a=np.c_[h,np.ones(len(h))];b=a[:t-3]
            check(p[t,2],a[t]@np.linalg.solve(np.eye(17)+b.T@b,b.T@y[:t-3]))
        forecasts=np.concatenate([p[:,:,:16],np.tile(h[:,None,8:],(1,1,2))],1)
        for key,begin,n in [('tail',1024,1021),('early',4096,128)]:
            for l,start in enumerate(range(begin,8192,2048)):
                e=(forecasts[start:start+n]-y[start:start+n,None,:16])**2
                check(row[key][j][l],[e[:,:,:8].mean((0,2)),e[:,:,8:].mean((0,2))])
    h=H[i];p=out[i,:,0];a=A[i]
    def comp(x):
        z=x-x[train].mean(0)
        return z@np.linalg.svd(z[train],full_matrices=False)[2][:4].T
    def fit(x):
        z=np.c_[x,np.ones(len(x))];w=z.shape[1]
        return z@np.linalg.lstsq(np.vstack([z[train],np.eye(w)]),np.vstack([a[train],np.zeros((w,8))]),rcond=None)[0]
    codes=features(h,p,train,seed)
    ans=np.stack([fit(z) for z in [comp(p),comp(h),codes[2],comp(p[:,:16]),h,p,h[:,:0]]],1)
    q=np.array([np.mean((ans[l]-a[l,None])**2,axis=(0,2)) for l in tails[2:]])
    check(q,row['q'])
    for e in row['samples']:
        l=e['t']
        for name,v in zip(['input','target','pred','code','truth','answer'],[h,Y[i],out[i],codes[0],a,ans]):check(v[l],e[name])
    t,b=np.array(row['tail']),np.array(row['early'])
    for j,name in enumerate(['local','linear']):
        z=2*j;g=1-t[:,2:,0,z]/t[:,2:,0,1]
        gates=[*(g[0]>=.05),*(g[0]>=g[1]+.03),*(t[0,:,:,1]>t[0,:,:,z]).flatten(),*(b[0,:,:,z]<=1.15*b[0,:,:,1]+.01).flatten()]
        check(gates,row['tests'][j]);assert row[name]==all(gates)
    v=[*(q[:,0]<=.95*q[:,-1]),any(r[0]<=.95*min(r[1:3]) for r in q),*[r[0]<=1.02*min(r[1:3])+.005 for r in q],*(q[:,0]<=1.1*q[:,5]+.005)]
    check(v,row['transfer']);assert row['passed']==(row['local'] and all(v))
print('verified windows, reservoir, forecasts, answers and decisions')
