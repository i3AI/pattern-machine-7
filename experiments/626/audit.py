from run import *
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-7)
def tiles(y,size):
    n=28//size
    return y.reshape(-1,n,size,n,size).mean((2,4))
def near(x,directions):
    i,j=np.indices(x.shape[-2:])
    return np.stack([x[..., (i+a)%len(i),(j+b)%len(i)] for a,b in directions],-1)
def basis(X,Y,V,variance=False):
    G=V.T@X@V
    if variance:return V@np.linalg.eigh(G)[1][:,-2:]
    H=V.T@Y
    W=np.linalg.solve(np.eye(len(G))+G,H)
    return np.linalg.qr(V@W@np.linalg.eigh(H.T@W)[1][:,-2:])[0]
def check(row,scores):
    y,_=world(row['k'])
    n=tiles(y,4);d=near(n,[(-1,-1),(-1,1),(1,1),(1,-1)]).reshape(-1,49,4)
    c=near(n,sides).reshape(-1,49,4)
    f=near(tiles(y,2),sides)
    A=np.zeros((8,8));B=np.zeros((8,4));C=np.zeros((64,64));D=np.zeros((64,4))
    X=np.zeros((65,65));Y=np.zeros((65,4))
    out=[];worst=-np.inf;fail=None;past=[]
    for t in range(3,len(y),4):
        # Independently gather each child's four pixels in raster order.
        r=np.stack([np.stack([y[t-l+dt,i+di::4,j+dj::4] for dt in (0,1) for di in (0,1) for dj in (0,1)],-1) for l in (3,1) for i in (0,2) for j in (0,2)],2).reshape(49,64)
        eq(r,inputs(y,t))
        if past:
            old=past[-1];z=old.reshape(-1,8)
            b=np.stack([f[h,i::2,j::2] for h in (t-5,t-3) for i in range(2) for j in range(2)],2).reshape(-1,4)
            A+=z.T@z;B+=z.T@b;C+=old.T@old;D+=old.T@c[t-2]
        if len(past)>=2:
            u=np.column_stack([past[-2],np.ones(49)])
            X+=u.T@u;Y+=u.T@d[t-3]
        past.append(r)
        if t<576 or t%24>15:continue
        def two(v):return basis(C,D,np.kron(np.eye(8),basis(A,B,np.eye(8),v)),v)
        vs=[two(False),basis(C,D,np.eye(64)),two(True),np.repeat(np.eye(2),32,axis=0)/32,np.eye(64),np.zeros((64,0))]
        predictions=[]
        for v in vs:
            J=np.column_stack([np.r_[v,np.zeros((1,v.shape[1]))],np.eye(65)[:,-1]])
            w=np.linalg.inv(J.T@X@J+np.eye(J.shape[1]))@(J.T@Y)
            predictions.append(np.column_stack([r@v,np.ones(49)])@w)
        p=np.stack(predictions);err=((p-d[t+5])**2).mean(-1)
        out.append(err.mean(1));dif=err[0]-err[4];j=dif.argmax()
        if dif[j]>worst:worst=dif[j];fail=t,j
        for a in row['samples']:
            if t!=a['t']:continue
            assert j==a['i']
            for key,value in dict(x=r[j],frames=y[t-3:t+1],future=y[t+5],target=d[t+5,j],pred=p[:,j],cost=err.mean(1)).items():eq(a[key],value)
            original,ch,vch=codes(A,B,C,D)
            eq(a['child'],r[j].reshape(8,8)@ch);eq(a['varChild'],r[j].reshape(8,8)@vch)
            for q,v in zip(a['code'],original):eq(q,r[j]@v)
    assert fail==(row['samples'][-1]['t'],row['samples'][-1]['i'])
    eq(out,scores);eq(row['cost'],[g.mean(0) for g in [scores[:64],scores[64:96],scores[96:],scores]])
if __name__=='__main__':
    rows=json.load(open(here/'results.json'));scores=np.load(here/'scores.npy')
    assert scores.shape==(12,144,6)
    for row,s in zip(rows,scores):check(row,s)
    a=np.array([r['cost'] for r in rows]);diff=a-a[:,:,:1]
    eq([r['win'] for r in rows],diff[:,:,4]>0)
    idx=np.random.default_rng([626,2]).choice(12,(50000,12))
    v=np.quantile(diff[idx].mean(1),[.025,.975],axis=0)
    eq(json.load(open(here/'estimates.json')),np.stack([diff.mean(0),*v,(diff>0).sum(0),diff.min(0),diff.argmin(0)],-1))
    print('626 replay, moments, samples and bootstrap verified')
