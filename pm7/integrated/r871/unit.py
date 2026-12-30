import numpy as np
from pm7.integrated.r870.unit import fit,moments,joint,ridge
def measure(x,y):
    return np.stack([fit(moments(z[:,:-1],z[:,1:]))[:,:12].reshape(-1,144) for z in [x,y]],1)
def select(mem,z):
    a=np.c_[z[:,0],np.ones(len(z))]
    e=a[:-1]@mem-z[:-1,1]
    p=a[-1]@mem
    j=(e**2).mean(1).argmin(0)
    return p[j,np.arange(12)],p[(e**2).sum((1,2)).argmin()],j
def study(train,raw,x,b,m):
    a=(train-m)@b.T
    c=(raw-m)@b.T
    def learn(z):return ridge(z[:,0],z[:,1])
    mem=np.stack([learn(h) for h in np.split(a,8)])
    rot=joint(np.diff(mem[:,:12],axis=0))
    long=learn(a)
    spec=np.stack([learn(h) for h in np.split(a,2)])
    codes=[];choice=[]
    for j,branch in enumerate(c):
        stream=np.concatenate([a[-32:],branch])
        for t in range(32,64):
            z=stream[t-8:t+1]
            v=np.r_[z[-1,0],1]
            part,whole,idx=select(mem,z)
            again=select(mem@rot.T,np.stack([z[:,0],z[:,1]@rot.T],1))[0]@rot
            codes.append([part,again,whole,v@long,v@learn(stream[t-32:t]),v@learn(stream[t-8:t]),v@(spec[j] if j<2 else spec.mean(0))])
            choice.append(idx)
    codes=np.array(codes).reshape(8,32,7,12)
    maps=(codes@b+m).reshape(8,32,7,12,12)
    pred=.5+np.einsum('sti,stmij->stmj',x-.5,maps)
    return dict(pred=np.concatenate([pred,np.full((8,32,1,12),.5)],2),mem=mem,rot=rot,code=c,codes=codes,choice=np.array(choice).reshape(8,32,12),a=a)

