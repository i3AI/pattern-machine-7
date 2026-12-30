import numpy as np
from pm7.integrated.r868.unit import joint,fit,moments
from pm7.integrated.r869.unit import ridge,moment

def frame(w):
    p=joint(np.diff(w,axis=0))
    m=w.mean(0)
    h=np.linalg.svd(((w-m)@p.T).transpose(2,0,1),False)[2][:,0]
    return m,(h[:,:,None]*p[:,None,:]).reshape(12,144)
def align(b,last):
    a=last@b.T
    r=np.empty_like(b)
    for _ in range(len(b)):
        j,i=np.unravel_index(np.abs(a).argmax(),a.shape)
        r[j]=b[i]*(1 if a[j,i]>=0 else -1)
        a[j]=0;a[:,i]=0
    return r
def apply(a,b,x):
    w=ridge(a,b)
    return x@w[:-1]+w[-1]
def lifetime(x,y,budget):
    slopes=fit(moments(x[:,:-1],x[:,1:]))[:,:12]
    after=fit(moments(y[:,:-1],y[:,1:]))[:,:12]
    raw=np.stack([slopes,after],1).reshape(-1,2,144)
    cov=np.stack([moment(x),moment(y)],1)
    maps=[];axes=[];aligned=[];centers=[];stale=[];matched=[];codes=[]
    for i in range(0,len(x),8):
        lo=max(i-budget,0)
        v=slopes[i:i+8].reshape(-1,144)
        out=np.zeros((8,8,144));out[:,6]=v
        if i:
            bank=raw[lo:i]
            m,b=frame(bank.reshape(-1,12,12));m=m.ravel()
            if i==8:fixed=(m,b);g=b
            else:g=align(b,aligned[-1])
            axes.append(b);aligned.append(g);centers.append(m)
            for hist,q in [(stale,b),(matched,g)]:
                hist.append((bank[-8:]-m)@q.T)
                if len(hist)>budget//8:hist.pop(0)
            for j,(mu,q,hist) in enumerate([(m,b,None),(m,b,stale),(m,g,matched),(*fixed,None)]):
                z=(bank-mu)@q.T if hist is None else np.concatenate(hist)
                a=(v-mu)@q.T
                r=apply(z[:,0],z[:,1],a)
                if j==0:codes.append(np.stack([a,r],1))
                out[:,j]=r@q+mu
            out[:,4]=apply(bank[:,0],bank[:,1],v)
            out[:,5]=apply(cov[lo:i,0],cov[lo:i,1],cov[i:i+8,0])
        else:codes.append(np.zeros((8,2,12)))
        maps.append(out)
    maps=np.concatenate(maps).reshape(-1,8,12,12)
    inputs=np.concatenate([x[:,-1:],y[:,:-1]],1)
    return dict(maps=maps,pred=.5+(inputs[:,None]-.5)@maps,axes=np.stack(axes),aligned=np.stack(aligned),centers=np.stack(centers),codes=np.concatenate(codes),raw=raw)

