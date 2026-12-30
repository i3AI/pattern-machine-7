import numpy as np
def predict(W,h):
    q=np.column_stack([h.reshape(len(h),24),np.ones(len(h))])
    return np.clip(.5+np.einsum('mij,mj->mi',W,q),0,1),q

def fit(w,q,e):
    g=e[:,:,None]*(.175*q/(1+(q*q).sum(1,keepdims=True)))[:,None,:]
    g[4]*=.5
    w+=g
def evaluate(W,U,h,t,b,mask):
    v=np.where(mask,b-.5,0.)
    buf=np.concatenate([t,v],axis=1)
    q=np.concatenate([buf[:,:16],buf[:,1:17],np.ones((len(v),16,1))],2)
    f=np.clip(.5+q[:,None]@W.transpose(0,1,3,2),0,1)
    u=np.column_stack([h.reshape(len(v),24),np.ones(len(v))])
    s=np.clip(.5+np.einsum('mkij,mj->mki',U,u),0,1)
    n=mask.sum(1)
    mean=v.sum(1)/np.maximum(n,1)
    cost=((f-b[:,None])**2*mask[:,None]).mean((2,3))*2
    cost+=(((s-.5-mean[:,None])**2)*(n[:,None]>0)).sum(2)/(n>0).sum(1)[:,None]
    return cost/2,mean
def probe(W,U,cent,z,m,domain):
    v=np.where(m,z-.5,0)
    mean=v.sum(1)/np.maximum(m.sum(1),1)
    cost=[]
    for i in range(2,len(z)):
        def rep(x):return np.broadcast_to(x,(6,*x.shape))
        h=rep(np.stack([np.zeros(12),mean[i-2]]))
        e,_=evaluate(W,U,h,rep(v[i-2,-2:]),rep(z[i-1]),rep(m[i-1]))
        sel=[e[0].argmin(),((cent-mean[i-1])**2).sum(1).argmin(),i%2,0,0,domain]
        f=np.clip(.5+W[np.arange(6),sel]@np.r_[v[i-1,-2:].ravel(),1],0,1)
        s=np.clip(.5+U[np.arange(6),sel]@np.r_[mean[i-2:i].ravel(),1],0,1)
        cost.append(((f-z[i,0])**2+(s-z[i].mean(0))**2).mean(1)/2)
    return np.mean(cost,0)
def observe(old,ops,x,m,pos,sign,order,rev,ref,visit):
    W,U=[np.tile(old[name][4,:,:,0],(6,2,1,1)) for name in ('fast','slow')]
    h,t=[np.repeat(old[name][4:5],6,0) for name in ('past','tail')]
    pose=np.tile(old['pose'][-1,4],(6,1))
    flip=np.full(6,old['flip'][-1,4])
    cent=np.zeros((2,12));r=np.arange(6);sel=np.zeros(6,int)
    def check():return np.stack([probe(W,U,cent,z,v,j) for j,(z,v) in enumerate(ref)])
    probes=[check()];records=[]
    for i,z in enumerate(x):
        sel[5]=visit[i]%2
        f,_=predict(W[r,sel],t);s,q=predict(U[r,sel],h)
        mix=(f+s+.5+h[:,1])/3
        p=pose.copy()
        target=np.where(flip,11-pos[i],pos[i])
        idx=np.take_along_axis(p,ops[:,target].T,axis=1)
        pred=np.take_along_axis(mix,idx,axis=1)
        choice=order[i][(sign[i]*pred[:,order[i]]).argmax(1)]
        truth=z[0,pose[:,ops[:,11-pos[i] if rev[i] else pos[i]]]]
        pose=np.take_along_axis(pose,ops[choice],axis=1)
        sensor=z[:,pose].transpose(1,0,2)
        if rev[i]:sensor=sensor[:,:,::-1]
        prior=(f+s)/2
        expected=np.take_along_axis(prior,pose,1)
        def loss(a):return (((sensor[:,:4]-a[:,None])**2)*m[i,:4]).sum((1,2))
        d=loss(expected)-loss(expected[:,::-1])
        oldflip=flip.copy()
        flip=np.where(d==0,flip,d>0)
        inv=np.argsort(pose,axis=1)
        inv=np.where(flip[:,None],11-inv,inv)
        b=np.take_along_axis(sensor,inv[:,None],2)
        mask=np.take_along_axis(np.broadcast_to(m[i],sensor.shape),inv[:,None],2)
        err,mean=evaluate(W,U,h,t,b,mask)
        j=i if i<2 else np.sum((cent-mean[1])**2,1).argmin()
        cent[j]+=(1 if i<2 else .05)*(mean[1]-cent[j])
        nxt=np.array([err[0].argmin(),j,i%2,0,0,visit[i]%2])
        records.append((pred,truth,choice,flip.copy(),pose.copy(),f,s,h[:,1].copy(),sensor[:,:4].copy(),oldflip,sel.copy(),nxt.copy(),err,mean))
        w=W[r,nxt];u=U[r,nxt]
        a0,_=predict(u,h)
        for y,a in zip(b.transpose(1,0,2),mask.transpose(1,0,2)):
            g,l=predict(w,t);fit(w,l,np.where(a,y-g,0))
            t[:,0]=t[:,1];t[:,1]=np.where(a,y-.5,0)
        fit(u,q,(.5+mean-a0)*(mask.sum(1)>0))
        W[r,nxt]=w;U[r,nxt]=u
        h[:,0]=h[:,1];h[:,1]=mean
        sel=nxt.copy()
        if i==len(x)-1 or visit[i+1]!=visit[i]:probes.append(check())
    return dict(zip('P truth choice flip pose F S last sensor oldflip sel nxt err mean'.split(),map(np.stack,zip(*records))),fast=W,slow=U,past=h,tail=t,probes=np.stack(probes),cent=cent,visit=visit)

