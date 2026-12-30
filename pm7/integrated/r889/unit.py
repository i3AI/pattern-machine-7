from pm7.integrated.r888.unit import *
from pm7.integrated.r883.unit import rank,predict,fresh
def play(x,m,k,g,s,c,state,goals):
    n=len(g);seed=[883,k,n]
    x=x.copy();orig=c.copy();c=c.copy()
    T=len(c)
    action=np.zeros((T,n));votes=np.zeros((2,T,n))
    feat=np.zeros((2,n,T,3));valid=np.zeros((T,n),bool)
    lab=np.zeros((T,n));choices=np.ones((T,7))
    shifts=np.zeros((T,7,n))
    n=x.shape[1];r=np.random.default_rng(seed)
    z=np.where(m,x-.5,0).T.copy();v=m.T.astype(float)
    links=np.tile((np.arange(n)[:,None]+[-2,-1,1,2])%n,(3,1))
    track=[];picks=[]
    prev=np.zeros((3*n,4,3,256))
    ave=np.zeros((3*n,4));last=ave.copy()
    own=np.zeros_like(z);mean=np.zeros(n)
    ownlast=np.zeros(n)
    onset=np.zeros_like(lab)
    out=np.zeros((len(x),3,2,n),np.float32)
    ix=np.arange(3*n)%n
    for t in range(0,len(x),256):
        trials=np.vstack([fresh(r,n,h) for h in np.split(links,3)])
        trials[n:2*n]=trials[:n] if t<4096 else trials[n:2*n]
        contacts=np.c_[links,trials]
        track.append(contacts.reshape(3,n,8))
        sl=slice(t,t+256)
        u=t//8;h=slice(max(0,u-256),u)
        effect=onset[h].T@c[h]
        axis=abs(effect).argmax(1)
        pol=np.where(effect[np.arange(n),axis]<0,-1,1)
        mat=(axis[:,None]==axis).astype(float)
        if t:
            w,bias=fit(feat[:,:,h],valid[h].T,(lab[h]*action[h]).T)
            flat,_=fit(np.broadcast_to(c[h],(n,len(c[h]),c.shape[1])),valid[h].T,lab[h].T)
            const=(lab[h]*action[h]).sum(0)/valid[h].sum(0).clip(1)
        signal=np.zeros((3*n,8,256));seen=v[contacts,sl];lag=np.zeros_like(signal)
        a=np.c_[ave,np.zeros_like(ave)];l=np.c_[last,np.zeros_like(last)]
        for j in range(256):
            i=t+j;step=i//8
            if j%8==0:
                for h0,L in enumerate([1,4,16]):
                    feat[:,:,step,h0]=votes[:,max(0,step-L):step].sum(1)/L
                sign=pol*c[step,axis]
                if step>=768:
                    guess=(w*feat[:,:,step]).sum(-1)+bias[...,0]
                    shifts[step,:2]=guess*sign
                    shifts[step,2:6]=[feat[0,:,step,1]*sign,const*sign,flat@c[step],sign*.15]
                    choices[step]=np.where(shifts[step]@goals[step]<0,-1,1)
                    if choices[step,0]<0:
                        c[step]*=-1
                        x[i:i+8]-=.30*s*state[step,g]
                action[step]=pol*c[step,axis]
                prior=np.c_[ownlast,l[:n,:4]]
                pred=.5 if not t else predict(prior[:,None],(weights[0][0][:n],weights[0][1][:n]))[:,0].astype(np.float32)+np.float32(.5)
                onset[step]=np.where(m[i],x[i]-pred,0)
            own[:,i]=ownlast
            z[:,i]=np.where(m[i],x[i]-.5,0)
            mean+=.1*(z[:,i]-v[:,i]*mean)
            ownlast=np.where(m[i],z[:,i],mean)
            lag[:,:,j]=l
            signal[:,:,j]=z[contacts,i]
            a+=.1*(signal[:,:,j]-seen[:,:,j]*a)
            l=np.where(seen[:,:,j],signal[:,:,j],a)
            if j%8==7:
                window=slice(i-7,i+1);count=m[window].sum(0)
                valid[step]=count>0
                lab[step]=np.where(count,(x[window]*m[window]).sum(0)/count.clip(1)-pred,0)
                votes[1,step]=lab[step]*action[step]
                votes[0,step]=(mat@votes[1,step])/(mat@valid[step]).clip(1)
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
    return dict(base=(out[:,0,0]+.5),cmd=c,choices=choices,shifts=shifts,x=x,action=action)

