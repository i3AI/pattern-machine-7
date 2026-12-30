import numpy as np
from pm7.integrated.r861.unit import replay

def fit(a,b):
    # Prefix statistics. Solve at phase end.
    z=np.column_stack([a,b,np.ones(len(a))])
    g=sum(np.outer(u,u) for u in z)
    n=len(z);d=a.shape[1];mu=g[-1,:-1]/n
    h=g[:-1,:-1]/n-np.outer(mu,mu)
    w=np.linalg.solve(h[:d,:d]+.01*np.eye(d),h[:d,d:])
    return np.vstack([w,mu[d:]-mu[:d]@w])
def apply(a,w):return a@w[:-1]+w[-1]
def runnet(x,m,c,w,u,old):
    def view(i,l,r):
        a=x[l:r,i:i+1];v=m[l:r,i:i+1]
        f=replay(a,v,w[i:i+1],u[i:i+1],0)[2]['P']
        f=np.where(v,a,f).reshape(-1,12)
        return f,(f-old['mu'][i])@old['basis'][0,i]
    a=view(0,0,640)[1].reshape(640,32)
    target=np.where(m[:,0],2*x[:,0]-1,0)+.5
    y=target.mean(1)
    t=a[:255];g=fit(t,y[1:256])
    basis=g[:-1]@np.linalg.svd(apply(t,g)-y[1:256].mean(0),False)[2][:2].T
    pool=np.linalg.svd(a[:256].reshape(256,8,4).mean(1)-a[:256].reshape(-1,4).mean(0),False)[2][:2].T
    pool=np.tile(pool/8,(8,1))
    train=a[256:639]
    fast=fit(train[:,-8:],target[257:640,0])
    slow=fit(train@basis,y[257:640])
    avg=fit(train@pool,y[257:640]);wide=fit(train,y[257:640])
    f,b=view(1,640,832)
    z=c[5120:6656];test=c[6656:]
    teacher=fit(z,b);raw=fit(z,f);late=fit(z,np.roll(b,37,axis=0))
    bridge=fit(old['f'][:2048,1],old['code'][:2048,0,0])
    new=apply(test,teacher).reshape(-1,32)
    reps=np.stack([new,new,apply(apply(test,raw),bridge).reshape(-1,32),apply(test,late).reshape(-1,32),view(0,832,1024)[1].reshape(-1,32),new*0,new],1)[:-1]
    short=apply(reps[:,:,-8:],fast)
    inputs=reps@basis;inputs[:,1]=new[:-1]@pool
    long=apply(inputs,slow);long[:,1]=apply(inputs[:,1],avg);long[:,6]=apply(new[:-1],wide)
    short[:,5]=target[257:640,0].mean(0);long[:,5]=y[257:640].mean(0)
    pred=np.clip([short,long],0,1)
    return dict(pred=pred,reps=reps,inputs=inputs,basis=basis,pool=pool,fast=fast,slow=slow,avg=avg,wide=wide,teacher=teacher,raw=raw,late=late,bridge=bridge,a=a,b=b)
