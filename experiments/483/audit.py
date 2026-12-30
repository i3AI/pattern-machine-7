from run import *
rows=json.loads((here/'results.json').read_text())
assert [r['seed'] for r in rows]==list(range(43200,43220))
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
w=[world(r['seed']) for r in rows]
s=np.concatenate([a for a,b in w]);mask=np.repeat(np.stack([b for a,b in w]),2,0)
assert (mask.sum(-1)==6).all() and (mask==mask[:,::4].repeat(4,axis=1)).all()
for a,b in w:check(np.sort(a.reshape(2,64,128,8),2)[0],np.sort(a.reshape(2,64,128,8),2)[1])
x=np.where(mask,s,np.nan);log={}
def save(i,p,a,h,f,u):log[i]=np.stack([h,f,u],1)
out=np.stack([np.stack(z,1) for z in stream(x,save)],1)
changed=x[:1,:66].copy();changed[:,65]*=-1
for j,(p,a) in enumerate(stream(changed)):
    check(p,out[:1,j,0])
    if j<65:check(a,out[:1,j,1])
for k,row in enumerate(rows):
    for e in row['examples']:
        i=e['i'];r=slice(2*k,2*k+2)
        check(e['current'],s[r,i]);check(e['visible'],mask[2*k,i]);check(e['pred'],out[r,i]);check(e['trace'],log[i][r])
    D=(out[r]-s[r,:,None,None,:])**2
    loss=np.take_along_axis(D,mask[r].argsort()[:,:,:2][:,:,None,None,:],axis=-1).mean(-1)
    def agg(seq):return np.stack([loss[:,idx].mean(1) for idx in seq],1)
    life=agg([np.arange(8192)//2048%2==j for j in range(2)])
    tail=agg([slice(i-1024,i) for i in range(2048,8193,2048)])
    start=agg([slice(i,i+128) for i in (4096,6144)])
    g=1-life[...,0]/life[...,5]
    for key,v in zip(['life','tail','start','gain'],[life,tail,start,g]):check(row[key],v)
    z=life[0,:,1];q=z[:,0]
    def test(indices):
        c=z[:,indices]
        return ((q[:,None]<=.98*c).all(1)).any() and (q[:,None]<=1.02*c+.005).all()
    gates=[*(g[0].flatten()>=.05),*(g[0,:,0]>=g[1,:,0]+.03),*(tail[0,...,0]<=1.05*tail[0,...,1]+.005).flatten(),*(start[0,...,0]<=1.15*start[0,...,1]+.01).flatten(),test([1,2])]
    check(gates,row['gates']);assert all(gates)==row['passed'] and test([3])==row['history']
# Single independent direct normal equation learner, including slow inputs.
def verify(data,slow=False):
    C=np.eye(8);U=np.tile(np.eye(9),(8,1,1));V=np.zeros((8,9));h=np.r_[1.,np.zeros(8)]
    a=b=np.ones(8);c=np.zeros(8)
    for i,y in enumerate(data):
        v=np.flatnonzero(np.isfinite(y))
        f=np.linalg.solve(U,V[...,None])[...,0]@h
        if slow:
            p=f;check(p,log[4*i][0,0])
        else:
            z=log[i][0,0];u=np.clip((a-c)/np.maximum(a+b-2*c,1.e-12),0,1)
            p=f+u*(z-f);check([f,u],log[i][0,1:]);check(p,out[0,i,0,0])
            a,b,c=[np.where(np.isfinite(y),.98*t+.02*r,t) for t,r in [(a,(f-y)**2),(b,(z-y)**2),(c,(z-y)*(f-y))]]
        e=np.nan_to_num(y-p);m=p+C[:,v]@np.linalg.solve(C[np.ix_(v,v)]+.05*np.eye(6),e[v]);m[v]=y[v]
        if not slow:check(m,out[0,i,1,0])
        C=.98*C+.02*np.outer(e,e);U[v]+=np.outer(h,h);V[v]+=y[v,None]*h;h[1:]=m
verify(x[0]);verify(x[0].reshape(-1,4,8).mean(1),True)
print('verified',np.sum([r['gates'] for r in rows],0))
