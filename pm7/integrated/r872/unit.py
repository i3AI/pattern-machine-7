import numpy as np
from pm7.integrated.r871.unit import measure,select,fit,moments,ridge
from pm7.integrated.r870.unit import frame

def stream(x):
    g=moments(x[:,:-1],x[:,1:])
    w=fit(g)
    mu,b=frame(w[:768,:-1])
    c=(w[:,:-1].reshape(len(x),144)-mu.ravel())@b.T
    z=np.stack([c[:-1],c[1:]],1)
    bank=np.stack([ridge(q[:,0],q[:,1]) for q in np.split(z[:71*32],71)])
    out=[];choice=[]
    for i in range(768,len(x)):
        end=(i-1)//32
        h=z[i-9:i]
        row=[];ids=[]
        for n in [24,48]:
            start=max(0,end-n)
            part,whole,j=select(bank[start:end],h)
            row.extend([part,whole]);ids.append(j+start)
        row.append(np.r_[c[i-1],1]@ridge(c[i-33:i-1],c[i-32:i]))
        out.append(row);choice.append(ids)
    out=np.stack(out);slopes=(out@b+mu.ravel()).reshape(-1,5,12,12)
    mean=x[767:-1].mean(1)
    a=x.reshape(-1,12)[768*32-1:-1].reshape(-1,32,12)
    pred=(a[:,None]-mean[:,None,None])@slopes+mean[:,None,None]
    prefix=np.concatenate([np.zeros_like(g[:1]),g.cumsum(0)])
    direct=np.stack([w[767:-1]]+[fit(prefix[768:-1]-prefix[768-n:-1-n]) for n in [32,768]],1)
    other=a[:,None]@direct[:,:,:12]+direct[:,:,None,-1]
    allpred=np.clip(np.concatenate([pred,other,np.broadcast_to(mean[:,None,None],(len(a),1,32,12))],1),0,1)
    return dict(pred=allpred,choice=np.stack(choice),codes=out,bank=bank,b=b,mu=mu,c=c,direct=direct)

