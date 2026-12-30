import numpy as np
def fit(W,q,e):
    W+=e[:,:,None]*(.35*q/(1+(q*q).sum(1,keepdims=True)))[:,None,:]
def predict(W,h):
    q=np.column_stack([h.reshape(len(h),24),np.ones(len(h))])
    return np.clip(.5+np.einsum('mij,mj->mi',W,q),0,1),q
def probe(W,U,z,m):
    v=np.where(m,z-.5,0)
    mean=v.sum(1)/np.maximum(m.sum(1),1)
    q=np.column_stack([v[1:-1,-2:].reshape(-1,24),np.ones(len(z)-2)])
    u=np.column_stack([mean[:-2],mean[1:-1],np.ones(len(z)-2)])
    a=np.clip(.5+q@W.transpose(0,2,1),0,1)
    b=np.clip(.5+u@U.transpose(0,2,1),0,1)
    return (((a-z[2:,0])**2+(b-z[2:].mean(1))**2)/2).mean((1,2))
def observe(old,ops,x,m,pos,sign,order,rev,ref):
    W,U,h,t=[np.repeat(old[name][None],7,0) for name in ('fast','slow','past','tail')]
    I=np.tile(np.arange(12),(7,1));pose=I.copy()
    flip=np.zeros(7,bool);r=np.arange(7)
    probes=[probe(W,U,*ref)]
    records=[]
    for i,z in enumerate(x):
        f,_=predict(W,t);s,q=predict(U,h)
        mix=(f+s+.5+h[:,1])/3
        p=pose.copy();p[5]=I[5]
        target=np.where(flip,11-pos[i],pos[i])
        idx=np.take_along_axis(p,ops[:,target].T,axis=1)
        pred=np.take_along_axis(mix,idx,axis=1)
        choice=order[i][(sign[i]*pred[:,order[i]]).argmax(1)]
        truth=z[0,pose[:,ops[:,11-pos[i] if rev[i] else pos[i]]]]
        pose=np.take_along_axis(pose,ops[choice],axis=1)
        sensor=z[:,pose].transpose(1,0,2)
        if rev[i]:sensor=sensor[:,:,::-1]
        prior=np.stack([(f[0]+s[0])/2,f[1],.5+h[2,1],f[3],s[4],f[5],f[6]])
        expected=np.take_along_axis(prior,pose,1)
        def loss(a):return (((sensor[:,:4]-a[:,None])**2)*m[i,:4]).sum((1,2))
        d=loss(expected)-loss(expected[:,::-1])
        oldflip=flip.copy()
        flip=np.where(d==0,flip,d>0)
        flip[1]=flip[5]=False;flip[6]=rev[i]
        inv=np.argsort(pose,axis=1)
        inv=np.where(flip[:,None],11-inv,inv);inv[5]=I[5]
        b=np.take_along_axis(sensor,inv[:,None],2)
        mask=np.take_along_axis(np.broadcast_to(m[i],sensor.shape),inv[:,None],2)
        records.append((pred,truth,choice,flip.copy(),pose.copy(),f,s,h[:,1].copy(),sensor[:,:4].copy(),oldflip))
        for y,a in zip(b.transpose(1,0,2),mask.transpose(1,0,2)):
            g,l=predict(W,t);fit(W,l,np.where(a,y-g,0))
            t[:,0]=t[:,1];t[:,1]=np.where(a,y-.5,0)
        n=mask.sum(1)
        mean=np.where(mask,b-.5,0).sum(1)/np.maximum(n,1)
        fit(U,q,(.5+mean-s)*(n>0))
        h[:,0]=h[:,1];h[:,1]=mean
        if i%192==191:probes.append(probe(W,U,*ref))
    return dict(zip('P truth choice flip pose F S last sensor oldflip'.split(),map(np.stack,zip(*records))),fast=W,slow=U,past=h,tail=t,probes=np.stack(probes))

