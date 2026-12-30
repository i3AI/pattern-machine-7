import numpy as np
from pm7.integrated.r627.credit import stream
directions=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j])
def hist(q):
    return np.bincount((q>0)@np.array([8,4,2,1]),minlength=16)
def features(y,k):
    counts=np.zeros((60,7,16),int);ex=[]
    for t,(_,p,x,L,U,heads) in enumerate(stream(y*2-1,k)):
        j=t//6
        counts[j]+=np.stack([hist(q) for q in L[:3]+U[:3]+[U[4]]])
        if t%6==0:
            i=np.argmax(x.var(1))
            ex.append(dict(i=i,x=x[i],child=[q.reshape(49,8,4)[i] for q in L[:3]],upper=[q[i] for q in U[:3]+[U[4]]],local=[v[:,h] for v,h in zip(p,[8*i,i,i])]))
    frame=y.reshape(60,24,28,28)
    delta=np.stack([np.histogram(np.diff(v,axis=0),bins=16,range=(-1,1))[0] for v in frame])
    align=np.stack([((np.roll(frame[:,:-1],(a,b),(2,3))-frame[:,1:])**2).mean((1,2,3)) for a,b in directions],1)
    return [v/v.sum(1,keepdims=True) for v in [*counts.transpose(1,0,2),delta]]+[align],ex,counts
def read(x,y):
    train=x[:24]
    z=(x-train.mean(0))/train.std(0).clip(1e-6)
    b=y[:24].mean(0)
    return b+z@np.linalg.solve(z[:24].T@z[:24]+np.eye(z.shape[1]),z[:24].T@(y[:24]-b))
def measure(scores,truth):
    present,absent=scores[:,truth],scores[:,~truth]
    gap=present[:,:,None]-absent[:,None,:]
    order=np.argsort(-scores,axis=1,kind='stable')[:,:truth.sum()]
    return np.stack([((gap>0)+.5*(gap==0)).mean((1,2)),truth[order].mean(1)])
