import numpy as np
def predict(z,W):
    C=[np.full((n,3),1/3) for n in (3,48,144,81)]
    log=np.zeros(4);a=np.arange(8);last=np.full(8,-1);age=np.zeros(8,int);seq=np.zeros(8,int)
    for t,x in enumerate(z[:-1]):
        forecasts=x@W
        if t>=4:
            keys=[last,last*16+age-1,(prev*3+last)*16+age-1,seq]
            p=np.stack([c[key] for c,key in zip(C,keys)])
            p/=p.sum(-1,keepdims=True)
            weights=np.exp(log-log.max());weights/=weights.sum()
            mix=(p*weights[:,None,None]).sum(0)
            yield np.concatenate([mix[None],p,np.full((1,8,3),1/3),np.eye(3)[mix.argmax(1)][None]]),weights,keys
        winner=((forecasts-z[t+1])**2).sum(2).argmin(0)
        if t>=4:
            log=.99*log+np.log(p[:,a,winner]).mean(1)
            for c,key in zip(C,keys):np.add.at(c,(key,winner),1)
        if t==0:prev=winner
        else:prev=np.where(last!=winner,last,prev)
        age=np.where(winner==last,np.minimum(16,age+1),1)
        last=winner;seq=(seq*3+winner)%81
