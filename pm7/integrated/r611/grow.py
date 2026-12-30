import numpy as np
from pm7.integrated.r608.relation import ridge,inputs
def network(z,base):
    x=z[:-1];y=z[1:];s=np.arange(8)
    d=(x[...,None]*y[:,:,None,:]).reshape(-1,8,64)
    l=sum(np.roll(d,i,0) for i in range(1,5))/4
    error=np.zeros((8,8));exclude=np.eye(8)*1e12
    a=np.zeros((len(x),5,8,8));a[:,2,s[:,None],(s[:,None]+np.arange(4))%8]=.25
    a[:,3]=.125;a[:,4]=np.eye(8)
    for t in range(128,len(x),64):
        u=max(4,t-512);v=max(128,t-512)
        D=l[4:t].reshape(-1,64);P=np.linalg.eigh(D.T@D)[1][:,-4:]
        c=l[u:t+64]@P
        w=ridge(inputs(x[u:t].reshape(-1,8),c[:-64].reshape(-1,4)),y[u:t].reshape(-1,8))
        estimate=inputs(np.repeat(x[t:t+64].reshape(-1,8),8,0),np.tile(c[-64:],(1,8,1)).reshape(-1,4))@w
        loss=((estimate.reshape(64,8,8,8)-y[t:t+64,:,None])**2).mean(-1)
        for j in range(64):
            dist=((c[j-64,:,None]-c[j-64,None,:])**2).sum(2)
            for i,e in enumerate((error,dist)):
                a[t+j,i,s,s]=.25
                a[t+j,i,s[:,None],np.argsort(e+exclude,kind='stable')[:,:3]]=.25
            error=.95*error+loss[j]
        if t==128:continue
        b=np.einsum('tmij,tjk->tmik',a[v:t+64],c[v-u:])
        predictions=[]
        residual=y[v:t]-base[v:t]
        for context,target in zip([b[:,0],b[:,3],b[:,4],np.roll(b[:,0],-1,1),b[:,0]],[residual]*4+[y[v:t]]):
            f=inputs(x[v:t+64].reshape(-1,8),context.reshape(-1,4))
            predictions.append(f[-512:]@ridge(f[:-512],target.reshape(-1,8)))
        yield np.stack(predictions,1).reshape(64,8,5,8).transpose(0,2,1,3),a[t:t+64,0],b[-64:,0]

def grow(z,base):
    raw,edges,code=map(np.concatenate,zip(*network(z[768:],base[768:])))
    n=len(base)-960
    old=base[960:];corr=raw[:n].copy();corr[:,4]-=old
    miss=z[961:961+n]-old
    for j in range(n):
        a=slice(max(0,j-16),j)
        num=(corr[a]*miss[a,None]).sum((0,2,3))
        den=(corr[a]**2).sum((0,2,3))
        w=np.clip(num/(den+1e-9),0,1)
        combined=old[j]+w[:,None,None]*corr[j]
        out=np.stack([combined[0],old[j],old[j]+corr[j,0],raw[j,4],combined[4],*combined[1:4],z[j+960]])
        yield out,w,edges[j],code[j],corr[j]
