from pm7.integrated.r887.unit import *
def persistent(x,k):
    y,g,s,c,state=world(x,k)
    r=np.random.default_rng([888,k,len(g)])
    f=np.ones_like(c)
    for i in range(1,len(c)):
        f[i]=np.where(r.random(c.shape[1])<np.where(f[i-1]>0,.04,.16),-f[i-1],f[i-1])
    return .7*x+.15+.15*s*(c*f).repeat(8,0)[:,g],g,s,c,c*f
def slow(x,m,b,c,d):
    T,n=b.shape
    idx=d['groups'].repeat(32,0);sg=d['signs'].repeat(32,0)
    action=sg*np.take_along_axis(c,idx,1)
    v=m.reshape(T,8,n).sum(1)
    y=(x*m).reshape(T,8,n).sum(1)/v.clip(1)-b
    z=np.where(v>0,y*action,0)
    group=np.empty_like(z)
    for t in range(0,T,32):
        mat=(idx[t,None,:]==idx[t,:,None]).astype(float)
        h=slice(t,t+32)
        group[h]=(z[h]@mat)/((v[h]>0)@mat).clip(1)
    glob=z.sum(1,keepdims=True)/(v>0).sum(1,keepdims=True).clip(1)
    votes=np.stack([group,z,np.broadcast_to(glob,z.shape)])
    cs=np.pad(votes.cumsum(1),((0,0),(1,0),(0,0)))
    time=np.arange(T)
    feat=np.stack([(cs[:,:-1]-cs[:,(time-l).clip(0)])/l for l in (1,4,16)],-1)
    out=np.broadcast_to(b[:,None],(T,6,n)).astype(float).copy()
    for t in range(32,T,32):
        h=slice(max(0,t-256),t);l=slice(t,t+32)
        def reg(a,r):
            w,q=fit(a[:,:,h],(v[h]>0).T,r[h].T)
            return ((a[:,:,l]@w[...,None])[...,0]+q).transpose(2,0,1)
        out[l,:3]+=reg(feat.transpose(0,2,1,3),z)*action[l,None]
        out[l,3]+=feat[0,l,:,1]*action[l]
        out[l,4]+=z[h].sum(0)/(v[h]>0).sum(0).clip(1)*action[l]
        out[l,5:]+=reg(np.broadcast_to(c,(1,n,T,c.shape[-1])),y)
    return dict(future=out.clip(0,1),feat=feat,action=action)

