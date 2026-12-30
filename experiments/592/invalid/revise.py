import numpy as np
from pm7.integrated.r591.steer import unit,emit,fit
def calibrate(a,z,y,Q):
    def lower(t,x):
        m=[unit(a[:t,j],z[:t,j],Q[j]) for j in (0,1)]
        h=np.stack([emit(x[:,j],mj)[0] for j,mj in enumerate(m)],1)
        return h,m
    h=np.vstack([lower(t,a[t:t+512])[0] for t in (1024,1536)])
    upper=unit(h[:-1],y[1026:2049],Q[2])
    p,lo=lower(2048,a[2048:3071])
    q=emit(p,upper)[0]
    err=z[2048:3071,:,:2]-p[:,:,:2]
    evidence=np.c_[y[2050:3073]-q,err[:,1]]
    raw=np.c_[y[2050:3073],y[2049:3072],z[2048:3071,1,:2],np.ones(len(q))]
    return lo,upper,fit(evidence,err[:,0]),fit(evidence[:,:2],err[:,0]),fit(raw,z[2048:3071,0,:2])
def revise(m,x,y,old,late):
    lo,upper,W,S,D=m
    p,q,u,last,noise,vis=old
    evidence=np.c_[y-q,vis-p[:,1,:2]]
    b=p[:,0,:2].copy()
    b[0]+=evidence[0]@W;b[1]+=evidence[1,:2]@S;b[2]+=late[2]@W
    b[4]=np.r_[y[4],last[4],vis[4],1.]@D
    b=b.clip(-1,1)
    a=np.zeros((6,2,12));a[:,:,0]=1;a[:,0,1:3]=b;a[:,0,3:5]=last;a[:,0,5:]=noise;a[:,1,1:3]=u
    result=emit(a,lo[0])[0][:,:2].clip(-1,1)
    result[5]=x[5,0]
    return result,evidence,b
