import numpy as np
from pm7.integrated.r851.unit import predict,update

def replay(x,m,w,u,scale,start=None):
    # time, site, frame, position
    W=w.copy();U=u.copy()
    n=len(w);one=np.ones((n,1))
    if start is None:
        t=np.zeros((n,2,12));h=t.copy();f=t[:,0].copy();s=f.copy();up=f.copy()
    else:
        t,h,f,s,up=[np.tile(start[key][1],(n,1,1) if key in ('tail','buf') else (n,1)) for key in ('tail','buf','last','prior','up')]
        t=t[:,-2:];h=h[:,-2:]
    rows=[]
    for z,v in zip(x,m):
        w0=W.copy();u0=U.copy()
        q=np.hstack([h.reshape(n,24),one,s,up])
        s=predict(U,q);frames=[];inputs=[]
        for j in range(8):
            b=np.hstack([t.reshape(n,24),one,f,s])
            f=predict(W,b)
            if scale:update(W,b,np.where(v[:,j],z[:,j]-.5-f,0))
            t[:,0]=t[:,1];t[:,1]=np.where(v[:,j],z[:,j]-.5,0)
            frames.append(f);inputs.append(b)
        up=np.mean(frames,0)
        count=v.sum(1)
        a=np.where(v,z-.5,0).sum(1)/np.maximum(1,count)
        if scale:update(U,q,(a-s)*(count>0))
        h[:,0]=h[:,1];h[:,1]=a
        if scale==.5:W=w0+.5*(W-w0);U=u0+.5*(U-u0)
        if start is None:rows.append((np.stack(frames,1)+.5,s+.5,np.stack(inputs,1),q))
    return W,U,dict(zip(('P','S','q','u'),map(np.stack,zip(*rows)))) if rows else {}

def shuffled(w,p):
    cols=np.r_[p,p+12,24,p+25,p+37]
    return w[p][:,cols]

def inherit(old,donors,x,m,k,perm):
    init=[np.tile(old[key][1],(12,1,1)) for key in ('fast','upper')]
    half=replay(x,m,*init,.5,old)
    out=[]
    for i,name in enumerate(('fast','upper')):
        pool=donors[name][2]
        out.append(np.stack([pool.mean(0),donors[name][3].mean(0),half[i].mean(0),pool[k],init[i][0],
            np.mean([shuffled(w,p) for w,p in zip(pool,perm)],0),np.zeros_like(pool[0])]))
    return out

def trial(x,m,w,u,perms):
    models=len(w);n=models*3
    w=np.tile(w,(3,1,1));u=np.tile(u,(3,1,1))
    scores=[];data=[];saved={}
    for j,(start,end,swap,adapt) in enumerate([(0,64,0,0),(0,64,1,0),(64,192,1,1),(0,64,0,0),(0,64,1,0)]):
        def layout(z):
            a=z[start:end]
            if swap:a=np.take_along_axis(a,perms[None,:,None,:],3)
            return a.repeat(models,axis=1)
        z=layout(x);v=layout(m)
        w,u,d=replay(z,v,w,u,adapt)
        for key in d:saved[key+str(j)]=d[key]
        for slow in (False,True):
            y=z.mean(2)[:,:,None] if slow else z
            p=d['S'][:,:,None] if slow else d['P']
            q=d['u'][:,:,None] if slow else d['q']
            e=((p-y)**2).mean(3).reshape(len(z),3,models,-1)
            for sl in ([slice(0,16),slice(-16,None)] if adapt else [slice(None)]):
                ix=np.arange(len(z))[sl]
                scores.append(e[ix].mean((0,3)))
                a,b,c=np.unravel_index(e[ix,:,0].argmax(),e[ix,:,0].shape)
                def ex(i,r,t):
                    ids=slice(r*models,(r+1)*models)
                    return dict(i=i,source=r,t=t,j=j,slow=slow,features=q[i,ids,t],pred=p[i,ids,t],truth=y[i,r*models,t])
                data.append([ex(ix[0],j%3,0),ex(ix[a],b,c)])
    return dict(**saved,fast=w,upper=u,scores=np.stack(scores)),data
