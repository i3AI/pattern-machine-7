import numpy as np
def pairs(z,gap=1):return z[:,gap:].transpose(0,2,1)@z[:,:-gap]
def sparse(c):
    return np.eye(c.shape[-1])[c.argmax(2)]*np.clip(c.max(2,keepdims=True),0,1)
def fit(z,rule,wire,r):
    n,w=len(z),z.shape[-1]
    c=pairs(z)
    m=pairs(abs(z))
    vote=(np.trace(c,axis1=1,axis2=2)>0).astype(int)
    g=np.zeros(n,int)
    a=r.normal(0,.001,(2,w,w))
    total=np.zeros_like(a);count=np.zeros_like(a)
    for i in range(0,n,128):
        end=i+128
        g[i:end]=(c[i:end].reshape(-1,w*w)@(a[1]-a[0]).ravel()>0)
        if i>=4096:continue
        for j in range(2):
            ix=g[i:end]==j
            total[j]+=c[i:end][ix].sum(0)
            count[j]+=m[i:end][ix].sum(0)
        a=total/np.maximum(count,1)
    def estimate(label,h):
        t=z[:4096]
        v=pairs(t,h);b=pairs(abs(t),h)
        return sparse(np.stack([v[label[:4096]==j].sum(0)/np.maximum(1,b[label[:4096]==j].sum(0)) for j in range(2)]))
    single=np.zeros(n,int)
    fast=sparse(a)
    mats=np.stack([fast,estimate(single,1),estimate(vote,1),estimate(rule,1),wire*.84,fast,np.zeros_like(fast)])
    slow=mats@mats@mats
    slow[5]=estimate(g,3)
    sel=np.stack([g,single,vote,rule,rule,g,single],1)
    pred=[]
    for j,mat in enumerate([mats,slow]):
        p=np.stack([z[4096:,-1]@b.T for b in mat.reshape(-1,w,w)],1).reshape(-1,7,2,w)
        pred.append(.5+.5*np.take_along_axis(p,sel[4096:,:,None,None],2)[:,:,0])
    return dict(P=np.stack(pred,1),sel=sel,mats=mats,slow=slow,corr=a,count=count)

