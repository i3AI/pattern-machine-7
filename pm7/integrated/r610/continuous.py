import numpy as np
from pm7.integrated.r608.relation import ridge,inputs
def network(z):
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
        for m in range(5):
            f=inputs(x[v:t+64].reshape(-1,8),b[:,m].reshape(-1,4))
            predictions.append([f[-512:]@ridge(f[:8*(t-h+1-v)],z[v+h:t+1].reshape(-1,8)) for h in (1,3)])
        flat=x[v:t+64].reshape(-1,8)
        predictions.append([flat[-512:]@ridge(flat[:8*(t-h+1-v)],z[v+h:t+1].reshape(-1,8)) for h in (1,3)])
        predictions.append([flat[-512:]]*2)
        yield np.array(predictions).reshape(7,2,64,8,8).transpose(2,1,0,3,4),a[t:t+64],b[-64:],c[-64:]
