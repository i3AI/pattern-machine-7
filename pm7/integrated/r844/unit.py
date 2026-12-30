import numpy as np
def contexts(last,i,domain):
    c=np.zeros((6,13));c[:,0]=1
    z=last[0];norm=np.linalg.norm(z)
    c[0,1:]=z/norm if norm>1e-8 else np.eye(12)[0]
    c[1,1]=1 if last[1].mean()>=0 else -1
    c[2,1+i%12]=1
    c[5,1+domain]=1
    c[[0,1,2,5]]/=np.sqrt(2)
    return c
def expand(w):
    b=np.zeros((6,12,25,13))
    b[:,:,:,0]=w
    b[[0,1,2,5]]*=np.sqrt(2)
    return b
def fit(W,q,e,c):
    g=e[:,:,None]*(.35*q/(1+(q*q).sum(1,keepdims=True)))[:,None,:]
    g[4]*=.5
    W+=g[:,:,:,None]*c[:,None,None,:]
def read(w,c):return np.einsum('mijk,mk->mij',w,c)
def predict(W,h):
    q=np.column_stack([h.reshape(len(h),24),np.ones(len(h))])
    return np.clip(.5+np.einsum('mij,mj->mi',W,q),0,1),q
def probe(W,U,z,m,domain):
    v=np.where(m,z-.5,0)
    mean=v.sum(1)/np.maximum(m.sum(1),1)
    errors=[]
    for j in range(2,len(z)):
        c=contexts(np.tile(mean[j-1],(6,1)),j,domain)
        f=np.clip(.5+read(W,c)@np.r_[v[j-1,-2:].ravel(),1],0,1)
        s=np.clip(.5+read(U,c)@np.r_[mean[j-2:j].ravel(),1],0,1)
        errors.append(((f-z[j,0])**2+(s-z[j].mean(0))**2).mean(1)/2)
    return np.mean(errors,0)
def observe(old,ops,x,m,pos,sign,order,rev,ref):
    W,U=[expand(old[name][0]) for name in ('fast','slow')]
    h,t=[np.repeat(old[name][:1],6,0) for name in ('past','tail')]
    pose=np.tile(old['pose'][-1,0],(6,1))
    flip=np.full(6,old['flip'][-1,0])
    def check():return np.stack([probe(W,U,z,v,j) for j,(z,v) in enumerate(ref)])
    probes=[check()]
    records=[]
    for i,z in enumerate(x):
        c=contexts(h[:,1],i,i//128%2)
        f,_=predict(read(W,c),t);s,q=predict(read(U,c),h)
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
        records.append((pred,truth,choice,flip.copy(),pose.copy(),f,s,h[:,1].copy(),sensor[:,:4].copy(),oldflip))
        for y,a in zip(b.transpose(1,0,2),mask.transpose(1,0,2)):
            g,l=predict(read(W,c),t);fit(W,l,np.where(a,y-g,0),c)
            t[:,0]=t[:,1];t[:,1]=np.where(a,y-.5,0)
        n=mask.sum(1)
        mean=np.where(mask,b-.5,0).sum(1)/np.maximum(n,1)
        fit(U,q,(.5+mean-s)*(n>0),c)
        h[:,0]=h[:,1];h[:,1]=mean
        if i%128==127:probes.append(check())
    return dict(zip('P truth choice flip pose F S last sensor oldflip'.split(),map(np.stack,zip(*records))),fast=W,slow=U,past=h,tail=t,probes=np.stack(probes))

