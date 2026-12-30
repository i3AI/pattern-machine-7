import numpy as np
from pm7.integrated.r483.reciprocal import Unit,Mixer,Correction

def recall(keys,answers,h,base,n):
    m=keys.shape[1];row=np.arange(3*n)[:,None]
    d=keys-h[:,None,:];dist=np.einsum('bki,bki->bk',d,d)
    idx=dist.argsort(1,kind='stable')[:,:12]
    v=dist[row,idx]
    idx[2*n:]=(idx[2*n:]+m//2)%m
    y=answers[row,idx]
    # Normalize separately for each observed target, including very distant neighbors.
    delta=np.where(np.isfinite(y),v[:,:,None],np.inf)
    ref=np.min(delta,axis=1,keepdims=True)
    weight=np.exp((np.where(np.isfinite(ref),ref,0)-delta)/2)
    den=weight.sum(1)
    return np.divide((weight*np.nan_to_num(y)).sum(1),den,out=base.copy(),where=den>0)

def stream(x,slots):
    n=len(x);N=3*n;rows=np.arange(N)
    slow=Unit(n);fast=Unit(n);flat=Unit(n,4);current=Correction(n)
    core=Unit(N);first=Mixer(N);second=Mixer(N);late=Correction(n)
    keys=np.zeros((N,512,16));answers=np.zeros((N,512,8))
    h=np.zeros((N,16));queue=[];total=np.zeros((n,8));count=total.copy()
    for i,v in enumerate(x.transpose(1,0,2)):
        if i%4==0:
            s=slow.predict();vis=np.where(np.isfinite(v))[1].reshape(n,6)
            sv=np.tile(s,(3,1));obs=np.tile(vis,(3,1))
        y=np.tile(v,(3,1));a=core.predict();base=first.predict(a,sv)
        if i>=4:
            old,target=queue.pop(0);j=np.tile(slots[:,i-4],3);k=rows[j<512]
            keys[k,j[k]]=old[k];answers[k,j[k]]=target[k]
            m=min(i-3,512);memory=recall(keys[:,:m],answers[:,:m],h,base,n)
        else:memory=base
        queue.append((h,y))
        joint=second.predict(base,memory)
        source=joint.copy();source[n:2*n]=base[n:2*n]
        state=core.finish(source,y,obs)
        display=late.revise(joint[n:2*n],v,vis)
        f=fast.predict();b=flat.predict();c=total/np.maximum(count,1)
        prior=np.stack([*np.split(joint,3),base[n:2*n],f,b,c],1)
        post=np.stack([state[:n],display,state[2*n:],state[n:2*n],fast.finish(f,v,vis),flat.finish(b,v,vis),current.revise(c,v,vis)],1)
        h=np.c_[h[:,8:],state]
        first.observe(y,a,sv);second.observe(y,base,memory)
        if i%4==3:slow.finish(s,x[:,i-3:i+1].mean(1),vis)
        total+=np.nan_to_num(v);count+=np.isfinite(v)
        yield np.stack([prior,post],1),np.stack([a,sv,first.weight,base,memory,second.weight],1).reshape(3,n,6,8).swapaxes(0,1)
