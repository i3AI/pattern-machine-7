import numpy as np
def regression(x,y):
    inv=np.linalg.inv(x.T@x+np.eye(x.shape[1])*.1*len(x))
    w=inv@(x.T@y)
    return (w-inv*(w.diagonal()/inv.diagonal())).T
def learn(z,maps,g):
    a=(z[:,:4]@(maps[1]-maps[0]).T)*z[:,1:]
    early=a[:,:2].mean(1);late=a[:,2:].mean(1)
    e=a.mean(1)
    weights=[];signals=[]
    for i in range(1536,len(z),32):
        valid=np.r_[np.arange(1536),np.arange(1920,i)][-384:]
        x=early[valid]
        w=regression(x,late[valid]);c=regression(x,x)
        if i==1536:frozen=w.copy()
        weights.append(np.stack([w,c,frozen]))
        b=e[i:i+32];h=g[i:i+32]
        pooled=np.where(h,2*(b*h).mean(1,keepdims=True),2*(b*(1-h)).mean(1,keepdims=True))
        signals.append(np.stack([b+b@w.T,b,b.mean(1,keepdims=True)+np.zeros_like(b),b+b@c.T,b+b@frozen.T,pooled,b*0],1))
    s=np.vstack(signals)
    idx=maps.argmax(2)[(s>0).astype(int),np.arange(g.shape[1])]
    gain=maps.max(2)[(s>0).astype(int),np.arange(g.shape[1])]
    gain[:,-1]=0
    p=np.repeat(z[1536:,-1,None],7,1)
    ans=[]
    for j in range(3):
        p=np.take_along_axis(p,idx,2)*gain
        if j!=1:ans.append(.5+.5*p)
    return dict(P=np.stack(ans,1),s=s,e=e,early=early,late=late,W=np.stack(weights),g=g)

