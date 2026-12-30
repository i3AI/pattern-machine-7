import numpy as np
def walk(idx):
    n=len(idx)
    q=np.eye(n)
    total=0.
    for _ in range(4):
        q=q[idx].mean(1)
        total=total+q
    return total
def evaluate(x,m,p,links,t,seed):
    n=len(p);rng=np.random.default_rng(seed)
    lane=p//12
    anchors=np.stack([rng.choice(np.where(lane==j)[0],256) for j in range(n//12)],1)
    x=x[t-512:t];v=m[t-512:t].astype(float)
    z=v*(x-.5);c=np.maximum(v.T@v,1)
    b=z.T@v
    s=np.maximum((z*z).T@v-b*b/c,0)
    score=np.abs(z.T@z-b*b.T/c)/np.sqrt(s*s.T+1e-12)
    a=links[:,:,:4]
    one=np.eye(n)[a[0]].mean(1)
    typ=(lane[:,None]%3==lane[None,:]%3)
    sim=np.stack([walk(a[0]),one,walk(a[1]),walk(a[2]),score,np.zeros_like(one),typ])
    ranks=sim[:,:,anchors].transpose(2,1,0,3)
    free=(np.arange(n)[None,:,None]!=anchors[:,None,:]).all(2)
    right=lane[:,None]==np.arange(n//12)
    def loss(r):
        wins=r==r.max(-1,keepdims=True)
        return 1-(wins*right[None,:,None]).sum(3)/wins.sum(3)
    e=loss(ranks);restricted=loss(np.where(typ[:,anchors].transpose(1,0,2)[:,:,None],ranks,-1))
    return dict(anchors=anchors,sim=sim,free=free,err=e,same=restricted)

