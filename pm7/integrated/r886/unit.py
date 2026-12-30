import numpy as np
from pm7.integrated.r881.unit import fresh,fit,predict
def rank(z,m,x,v):
    mask=m[:,None]*v
    n=np.maximum(mask.sum(-1,keepdims=True),1)
    a=mask*(z[:,None]-(mask*z[:,None]).sum(-1,keepdims=True)/n)
    b=mask*(x-(mask*x).sum(-1,keepdims=True)/n)
    return abs((a*b).sum(-1))/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)+1e-12)
def schedule(k,n,T):
    return np.random.default_rng([886,k,n,0]).random((T,n)).argsort(1)
def live(x,order,seed):
    n=x.shape[1];T=len(x);h=n//4
    rngs=[np.random.default_rng(seed) for _ in range(3)]
    z=np.zeros((3*n,T));v=np.zeros_like(z)
    prior=risk=np.zeros((1,n))
    links=np.tile((np.arange(n)[:,None]+[-2,-1,1,2])%n,(3,1))
    track=[];picks=[]
    prev=np.zeros((3*n,4,3,256))
    ave=np.zeros((3*n,4));last=ave.copy()
    own=np.zeros_like(z);mean=np.zeros(3*n)
    out=np.zeros((T,3,2,n),np.float32)
    ix=np.arange(3*n);offset=(ix//n*n)[:,None]
    for t in range(0,T,256):
        trials=np.vstack([fresh(r,n,h0) for r,h0 in zip(rngs,np.split(links,3))])
        sl=slice(t,t+256)
        perm=order[sl];opt=perm[:,2*h:]
        scores=np.vstack([risk[0],(prior-risk)[min(1,len(risk)-1)],np.zeros((1,n))])
        if t<1024 or t%6144>=5120:scores*=0
        choice=np.take_along_axis(opt[None],(-scores[:,opt]).argsort(2,kind='stable')[:,:,:h],2)
        common=np.zeros((256,n),bool)
        np.put_along_axis(common,perm[:,h:2*h],True,1)
        mask=np.tile(common,(3,1,1))
        np.put_along_axis(mask,choice,True,2)
        v[:,sl]=mask.transpose(0,2,1).reshape(3*n,256)
        z[:,sl]=np.where(v[:,sl],np.tile(x[sl].T-.5,(3,1)),0)
        for j in range(t,t+256):
            mean+=.1*(z[:,j]-v[:,j]*mean)
            if j+1<T:own[:,j+1]=np.where(v[:,j],z[:,j],mean)
        contacts=np.c_[links,trials]
        track.append(contacts.reshape(3,n,8))
        signal=z[contacts+offset,sl];seen=v[contacts+offset,sl]
        lag=np.zeros_like(signal)
        a=np.c_[ave,np.zeros_like(ave)];l=np.c_[last,np.zeros_like(last)]
        for j in range(256):
            lag[:,:,j]=l
            a+=.1*(signal[:,:,j]-seen[:,:,j]*a)
            l=np.where(seen[:,:,j],signal[:,:,j],a)
        if t:
            q=np.concatenate([own[ix,None,sl],lag[:,:4],signal[:,:4]],1).transpose(0,2,1)
            for j,size in enumerate([5,9]):
                out[sl,:,j]=predict(q[:,:,:size],weights[j]).reshape(3,n,256).transpose(2,0,1)
        prior=risk
        risk=np.square(np.where(common[None],out[sl,:,0].transpose(1,0,2)-z[:,sl].reshape(3,n,256).transpose(0,2,1),0)).sum(1)/np.maximum(1,common.sum(0))
        if t==0:prior=risk
        buf=np.stack([signal,seen,lag],2)
        past=np.concatenate([prev,np.zeros_like(prev)],1)
        start=max(t-256,0)
        data=np.concatenate([past,buf],3)[:,:,:,-(t+256-start):]
        x0=z[ix,start:t+256];v0=v[ix,start:t+256]
        score=rank(x0,v0,data[:,:,0],data[:,:,1])
        ids=score.argsort(1)[:,-4:]
        picks.append(ids.reshape(3,n,4))
        row=np.arange(3*n)[:,None]
        links=contacts[row,ids]
        prev=buf[row,ids];ave=a[row,ids];last=l[row,ids]
        val=data[row,ids]
        q=np.concatenate([own[ix,None,start:t+256],val[:,:,2],val[:,:,0]],1).transpose(0,2,1)
        weights=[fit(q[:,:,:size],v0,x0) for size in [5,9]]
    return dict(mask=v.T.reshape(T,3,n).astype(bool),pred=out+.5,contacts=np.stack(track),picks=np.stack(picks))
