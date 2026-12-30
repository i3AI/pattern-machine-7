import numpy as np
from pm7.integrated.r881.unit import fit,predict,features
def step(z,v,h,idx,random=False):
    n=len(idx);up=idx[idx];allow=(up!=np.arange(n)[:,None,None])
    now=z[up]*allow[:,:,:,None]
    a=np.concatenate([h[idx][:,:,None],h[up],now],2).transpose(0,1,3,2)
    r=features(z[:,256:],h[:,256:],idx)
    observed=z[idx,256:].transpose(0,2,1)
    seen=v[idx,256:].transpose(0,2,1)
    def messages(size):
        w=fit(a[:,:,:256,:size],v[idx,:256],z[idx,:256])
        p=predict(a[:,:,256:,:size],w).transpose(0,2,1)
        return np.where(seen,observed,p)
    def read(b):
        w=fit(b[:,:256],v[:,256:512],z[:,256:512])
        return predict(b[:,256:],w).T
    def sub(msg):return read(np.concatenate([r[:,:,:5],msg],2))
    msg=messages(9)
    relay=sub(msg)
    if random:return relay
    wide=read(np.concatenate([r,now[:,:,:,256:].reshape(n,16,512).transpose(0,2,1)],2))
    prev=np.where(seen,observed,h[idx,256:].transpose(0,2,1))
    return [relay,read(r),sub(messages(5)),sub(prev),wide],msg[:,256:]
def stream(x,m,net,old):
    z=np.where(m,x-.5,0).T.copy();v=m.T.astype(float)
    h=np.zeros_like(z);avg=np.zeros(len(z))
    for t in range(len(x)-1):
        avg+=.1*(z[:,t]-v[:,t]*avg)
        h[:,t+1]=np.where(m[t],z[:,t],avg)
    out=np.full((len(x),7,len(z)),.5,np.float32)
    msg=np.full((len(x),len(z),4),.5,np.float32)
    for i in range(512,len(x),256):
        sl=slice(i-512,i+256)
        args=z[:,sl],v[:,sl],h[:,sl]
        a,b=step(*args,net[i//256,1])
        a.append(step(*args,net[i//256,2],True))
        out[i:i+256,:6]=np.stack(a,1)+.5
        out[i:i+256,6]=old[i:i+256]
        msg[i:i+256]=b.transpose(1,0,2)+.5
    return dict(pred=out,msg=msg)

