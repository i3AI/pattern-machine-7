from run import *
rows=json.load(open(here/'results.json'));s=json.load(open(here/'estimates.json'))[0]
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def fit0(a,b):return np.linalg.solve(a.T@a+1.1*np.eye(a.shape[1]),a.T@b)
def solve(a,b,R):
    U=[]
    for j in range(2):
        W=fit0(a[:,j],np.einsum('ij,ik->ijk',b,a[:,1-j]@R[1-j]).reshape(len(a),-1))
        U.append(np.linalg.svd(W,full_matrices=False)[0][:,:4])
    def lift(x):
        l,r=[x[:,j]@U[j] for j in range(2)]
        return np.c_[l,r,np.einsum('ni,nj->nij',l,r).reshape(-1,16)]
    W=fit0(lift(a),b)
    return lambda x:lift(x)@W
def desc(f):
    a,b=f[:,0],f[:,1]
    return np.array([np.abs(u).mean((1,2)) for u in (b-.5,b-a,b[:,:,1:]-b[:,:,:-1],b[:,1:]-b[:,:-1])]).T
i,j=np.divmod(np.arange(196),14)
zone=(i//7)*2+j//7
def prep(f):
    l=np.stack([desc(f[:,:,u:u+14,v:v+14]) for u in (0,14) for v in (0,14)],1)
    x=np.stack([4*(f[:,:2,(2*i+p)%28,(2*j+q)%28]-.5) for p in range(-1,3) for q in range(-1,3) if p in (0,1) or q in (0,1)],-1).transpose(0,2,1,3)
    return x,l,desc(f)
for k,row in enumerate(rows):
    f=src.old.world(k).reshape(-1,3,28,28)
    rng=np.random.default_rng([601,k]);o=np.array([rng.permutation(196)[:8] for _ in f])
    R=[np.linalg.qr(rng.normal(size=(12,8)))[0] for _ in range(2)]
    x,l,g=prep(f);lab=(k+np.arange(384)//64)%2
    A=np.arange(384).repeat(8);B=o.flatten()
    a=x[A,B];b=4*src.tile(f[:,2]-f[:,1])[A,B];L=l[A,zone[B]];G=g[A];D=lab[A]
    loss=[[] for _ in range(4)]
    for t in (128,192,256,320):
        n=8*t;cache={}
        for mix in ([0,1] if t in (128,256) else [0]):
            z=f[t:t+8].copy()
            if mix:
                for h in range(8):
                    sl=slice(0,14) if lab[t]!=h%2 else slice(14,28)
                    z[h,:,:,sl]=f[t+h+64,:,:,sl]
            X,M,H=prep(z)
            for h in range(8):
                y=src.tile(z[h,2])[0];out=np.tile(src.tile(z[h,1]),(8,1,1));rate=[]
                for w in range(4):
                    dest=zone==w;d=(h+w)%2 if mix else lab[t]
                    def near(u):return np.sort(np.lexsort((-np.arange(n),np.linalg.norm(u,axis=1)))[:512])
                    v=L[:n]-M[h,w]
                    sets=[near(v),near(G[:n]-H[h]),near(v[:,0:1]),near(v[:,1:2]),np.arange(n),np.arange(n-512,n),np.flatnonzero(D[:n]==d)[-512:]]
                    rate.append([(D[q]==d).mean() for q in sets])
                    for c,q in enumerate(sets):
                        key=q.tobytes()
                        if key not in cache:cache[key]=solve(a[q],b[q],R)
                        out[c,dest]+=cache[key](X[h,dest])/4
                out=out.clip(0,1)
                for d in ([0,1] if mix else [lab[t]]):
                    idx=2*mix+d;mask=((j//7+h)%2==d)&(j%7>0)&(j%7<6) if mix else np.ones(196,bool)
                    eq(np.mean(np.array(rate)[(d+h)%2::2] if mix else rate,0),row['rates'][idx][len(loss[idx])])
                    loss[idx].append(((out[:,mask]-y[mask])**2).mean((1,2)))
                    for e in row['samples'][idx*2:idx*2+2]:
                        if e['t']==t+h:
                            for name,val in dict(input=z[h,:2],target=z[h,2],mask=mask,out=src.image(out),rate=rate).items():eq(e[name],val)
    eq(loss,row['loss']);eq(np.mean(loss,1),row['cost'])
    for i0,u in enumerate(np.array(loss)):
        eq(row['samples'][2*i0+1]['val'],(u[:,0]-u[:,4]).max())
    print(k,flush=True)
a=np.array([r['cost'] for r in rows]);eq(a.mean(0),s['cost'])
draw=np.random.default_rng([602,2]).integers(12,size=(50000,12))
for ix,c in enumerate((0,6,4)):
    v=a-a[...,[c]]
    lo,hi=np.percentile(v[draw].mean(1),[2.5,97.5],axis=0)
    eq(np.stack([v.mean(0),lo,hi,(v>0).sum(0),v.min(0),v.argmin(0)],-1),s['effects'][ix])
print('verified')
