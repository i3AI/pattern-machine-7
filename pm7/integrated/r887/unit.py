import numpy as np
from pm7.integrated.r883.unit import live,fit
def world(x,k):
    n=x.shape[1];r=np.random.default_rng([887,k,n])
    g=r.permutation(n)//6;s=r.choice([-1,1],n)
    c=r.choice([-1,1],(len(x)//8,n//6))
    state=c*np.where(r.random(c.shape)<.2,-1,1)
    return .7*x+.15+.15*s*state.repeat(8,0)[:,g],g,s,c,state
def route(g,s):
    return (g[:,None]==g)*s[:,None]*s-np.eye(len(s))
def measure(z,m):
    y=z.reshape(-1,8,z.shape[1])[:,1:];v=m.reshape(y.shape[0],8,-1)[:,1:]
    return np.stack([z[::8],(y*v).sum(1)/np.maximum(1,v.sum(1))],1),np.stack([m[::8],v.any(1)],1)
def infer(x,m,base,g,s,c):
    n=len(g);T=len(c)
    y,v=measure(x,m);b=base[::8]
    e=(y[:,0]-b)*v[:,0]
    out=np.broadcast_to(b[:,None,None,:],(T,5,2,n)).copy().astype(float)
    msg=np.zeros((T,4,n));groups=[];signs=[]
    for t in range(0,T,32):
        h=slice(max(0,t-256),t);l=slice(t,t+32)
        eff=e[h].T@c[h];idx=abs(eff).argmax(1)
        sign=np.where(eff[np.arange(n),idx]<0,-1,1)
        groups.append(idx);signs.append(sign)
        if not t:continue
        corr=e[h].T@e[h];np.fill_diagonal(corr,0)
        passive=np.zeros_like(corr)
        ids=abs(corr).argsort(1)[:,-5:]
        np.put_along_axis(passive,ids,np.sign(np.take_along_axis(corr,ids,1)),1)
        for j,r in enumerate([route(idx,sign),passive,route(g,s)]):
            msg[l,j]=e[l]@r.T/np.maximum(1,v[l,0]@abs(r.T))
        def feats(a):
            return np.concatenate([np.broadcast_to(c[a],(4,n,len(c[a]),c.shape[1])),msg[a].transpose(1,2,0)[...,None]],-1)
        w,q=fit(feats(h)[:,None],v[h].transpose(1,2,0), (y[h]-b[h,None]).transpose(1,2,0))
        out[l,:4]+=((feats(l)[:,None]@w[...,None])[...,0]+q).transpose(3,0,1,2)
    return dict(pred=out.clip(0,1),groups=np.array(groups),signs=np.array(signs),msg=msg)

