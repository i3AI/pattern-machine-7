import numpy as np
def bank(z,kind):
    n=6 if kind==1 else 1
    G=np.tile(np.eye(8),(6,1,1));H=np.zeros_like(G)
    rows=[np.zeros((8**i,8),np.int32) for i in range(7)]
    key=np.array([np.full(8,6*(8**i-1)//7) for i in range(7)])
    log=np.zeros(7);prev=z[0];sites=np.arange(8)
    for t,x in enumerate(z[:-1]):
        A=np.r_[np.arange(n),6,7]
        opts=np.zeros((8,8,8));opts[:n]=x@np.linalg.solve(G[:n],H[:n]);opts[6]=x;opts[7]=2*x-prev
        counts=np.array([r[k] for r,k in zip(rows,key)])
        alpha=np.zeros(8);alpha[A]=1/len(A)
        p=(counts+alpha)/(counts.sum(2,keepdims=True)+1)
        w=np.exp(log-log.max());w/=w.sum()
        prob=np.einsum('a,aij->ij',w,p)
        base=np.einsum('jk,kjd->jd',prob,opts)
        y=z[t+1];se=((opts-y)**2).sum(2);se[n:6]=np.inf;win=se.argmin(0)
        yield base,opts,prob,win,n
        for j in range(n):
            m=win==j if kind!=2 else np.ones(8,bool)
            G[j]+=x[m].T@x[m];H[j]+=x[m].T@y[m]
        log=.99*log+np.log(p[:,sites,win]).mean(1)
        for d,r in enumerate(rows):
            np.add.at(r,(key[d],win),1)
            key[d]=(key[d]*8+win)%len(r)
        if t%8==0:total=np.zeros_like(se);zero=np.zeros(8)
        total+=se;zero+=(y*y).sum(1)
        if kind==0 and t%8==7 and n<6:
            bad=total.min(0)>zero
            if bad.any():
                a=z[t-7:t+1,bad].reshape(-1,8);b=z[t-6:t+2,bad].reshape(-1,8)
                G[n]+=a.T@a;H[n]+=a.T@b;n+=1
        prev=x

def complete(z,kind,edge,order):
    b,o,p,win,count=map(np.stack,zip(*bank(z,kind)))
    error=z[1:]-b
    v=np.eye(8)[win]-p
    s=np.einsum('tjk,tkid->tijd',v,o)
    a=np.stack([s,np.broadcast_to(error[:,None],s.shape)],1)
    product=(a*error[:,None,:,None]).sum(-1);power=(a*a).sum(-1)
    gain=np.zeros_like(power);num=0;den=0
    for i in range(len(b)):
        gain[i]=np.clip(num/(den+1e-8),0,1)
        num=.95*num+product[i];den=.95*den+power[i]
    t=np.arange(192,len(b));vis=order[t,:4]
    def select(x,j=vis):return x[t[:,None,None],np.arange(8)[None,:,None],j[:,None,:]]
    m=edge[:len(t)][np.arange(len(t))[:,None,None],np.arange(8)[None,:,None],vis[:,None,:]]
    def avg(x):return (m[...,None]*x).sum(2)/m.sum(2).clip(1)[...,None]
    scaled=select(s)*select(gain[:,0])[...,None]
    inc=[avg(scaled),np.zeros_like(b[t])]
    if kind==0:inc.extend([scaled.mean(2),avg(select(s,np.roll(vis,1,1))*select(gain[:,0])[...,None]),avg(select(a[:,1])*select(gain[:,1])[...,None])])
    return b[t,None]+np.stack(inc,1),(o,p,win,count,gain)
