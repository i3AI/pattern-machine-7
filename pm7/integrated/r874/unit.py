import numpy as np

def corrections(p,y,q,t):
    # Previous completed chunks only.
    e=(y-p).reshape(-1,32,12)
    s=np.concatenate([np.zeros((1,12,12)),(e.transpose(0,2,1)@e).cumsum(0)])[:-1]
    a=np.arange(len(s))
    g=((s-s[np.maximum(0,a-8)])/(32*np.clip(a,1,8))[:,None,None]).repeat(32,0)
    i=np.arange(len(y))
    v=g[i[:,None],q,q]
    b=g[i[:,None,None],q[:,:,None],t[:,None,:]]
    base=p[i[:,None],t]
    obs=(y-p)[i[:,None],q]
    pred=np.clip(base[:,None]+b*obs[:,:,None]/(v[:,:,None]+.005),0,1)
    return pred,(b*b).mean(2)/(v+.005),v
def readout(f,r):
    scores=np.zeros_like(r)
    for i in range(32,len(r),32):
        a=f[max(0,i-256):i].reshape(-1,f.shape[-1]);b=r[max(0,i-256):i].ravel()
        mu=a.mean(0);sd=np.maximum(a.std(0),1e-6)
        u=(a-mu)/sd
        w=np.linalg.solve(u.T@u+len(u)*.01*np.eye(u.shape[1]),u.T@(b-b.mean()))
        scores[i:i+32]=(f[i:i+32]-mu)/sd@w+b.mean()
    return scores
def study(y,p,x,m,u,h,order):
    q,t=order[:,:6],order[:,6:]
    i=np.arange(len(y));a=i[:,None]
    z,g,v=corrections(p,y,q,t)
    direct,d,_=corrections(x,y,q,t)
    mean,b,_=corrections(m,y,q,t)
    base=p[a,t];truth=y[a,t]
    delta=abs(x-u)
    e=delta[a,q];j=delta[a,t].mean(1,keepdims=True)
    r=abs(p[a,q]-.5);w=h[a,q]
    f=np.stack(np.broadcast_arrays(g,v,e,j,r,w,g*e,g*j,g*w,e*j,v*r),2)
    gain=(((base-truth)**2)[:,None]-(z-truth[:,None])**2).mean(2)
    score=readout(f,gain)
    pick=np.stack([score.argmax(1),g.argmax(1),v.argmax(1),e.argmax(1),i*0,i*0-1,d.argmax(1),b.argmax(1),d.argmax(1),b.argmax(1)],1)
    pred=np.stack([base if k==5 else (direct if k==6 else mean if k==7 else z)[i,c] for k,c in enumerate(pick.T)],1)
    return dict(pred=pred,pick=pick,score=score,g=g,truth=truth)

