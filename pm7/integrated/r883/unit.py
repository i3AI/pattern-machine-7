import numpy as np
from pm7.integrated.r881.unit import fresh,fit,predict
def rank(z,m,x,v):
    mask=m[:,None]*v
    n=np.maximum(mask.sum(-1,keepdims=True),1)
    a=mask*(z[:,None]-(mask*z[:,None]).sum(-1,keepdims=True)/n)
    b=mask*(x-(mask*x).sum(-1,keepdims=True)/n)
    return abs((a*b).sum(-1))/np.sqrt((a*a).sum(-1)*(b*b).sum(-1)+1e-12)
def live(x,m,seed):
    n=x.shape[1];r=np.random.default_rng(seed)
    z=np.where(m,x-.5,0).T.copy();v=m.T.astype(float)
    links=np.tile((np.arange(n)[:,None]+[-2,-1,1,2])%n,(3,1))
    track=[];picks=[]
    prev=np.zeros((3*n,4,3,256))
    ave=np.zeros((3*n,4));last=ave.copy()
    own=np.zeros_like(z);mean=np.zeros(n)
    for t in range(len(x)-1):
        mean+=.1*(z[:,t]-v[:,t]*mean)
        own[:,t+1]=np.where(m[t],z[:,t],mean)
    out=np.zeros((len(x),3,2,n),np.float32)
    ix=np.arange(3*n)%n
    for t in range(0,len(x),256):
        trials=np.vstack([fresh(r,n,h) for h in np.split(links,3)])
        trials[n:2*n]=trials[:n] if t<4096 else trials[n:2*n]
        contacts=np.c_[links,trials]
        track.append(contacts.reshape(3,n,8))
        sl=slice(t,t+256)
        signal=z[contacts,sl];seen=v[contacts,sl]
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
        buf=np.stack([signal,seen,lag],2)
        past=np.concatenate([prev,np.zeros_like(prev)],1)
        start=max(t-256,0)
        data=np.concatenate([past,buf],3)[:,:,:,-(t+256-start):]
        x0=z[ix,start:t+256];v0=v[ix,start:t+256]
        score=rank(x0,v0,data[:,:,0],data[:,:,1])
        score[2*n:]=r.random((n,8))
        ids=score.argsort(1)[:,-4:]
        if t>=4096:ids[n:2*n]=np.arange(4)
        picks.append(ids.reshape(3,n,4))
        row=np.arange(3*n)[:,None]
        links=contacts[row,ids]
        prev=buf[row,ids];ave=a[row,ids];last=l[row,ids]
        val=data[row,ids]
        q=np.concatenate([own[ix,None,start:t+256],val[:,:,2],val[:,:,0]],1).transpose(0,2,1)
        weights=[fit(q[:,:,:size],v0,x0) for size in [5,9]]
    return dict(pred=out+.5,contacts=np.stack(track),picks=np.stack(picks))
