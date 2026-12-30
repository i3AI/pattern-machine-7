import numpy as np

def update(x,y,mask):
    a=np.concatenate([x,np.ones((*x.shape[:2],1))],2)
    return (a.transpose(0,2,1)[:,None]*mask.transpose(0,2,1)[:,:,None])@a[:,None],(y*mask).transpose(0,2,1)@a
def solve(g,h):
    count=g[:,:,-1,-1:]
    n=np.maximum(count,1)
    mu=g[:,:,-1,:12]/n
    avg=h[:,:,-1:]/n
    c=g[:,:,:12,:12]/n[...,None]-mu[...,None]*mu[:,:,None]
    w=np.linalg.solve(c+.01*np.eye(12),((h[:,:,:12]/n)-avg*mu)[...,None])[...,0]
    bias=np.where(count[:,:,0]>0,(avg[:,:,0]-(w*mu).sum(2)),.5)
    return w,bias
def online(x,order):
    n=len(x)
    ix=np.arange(5)
    state=np.full((5,12),.5)
    w=np.zeros((4,12,12));bias=np.full((4,12),.5)
    cross=np.zeros((5,12,12))
    g=0;h=0;errors=0;counts=0;history=[]
    prior=np.empty((n,5,12));post=np.empty_like(prior);pick=np.empty((n,5),np.int8)
    for start in range(0,n,32):
        var=cross.diagonal(axis1=1,axis2=2)+.005
        weight=cross/var[:,:,None]
        a=np.empty((4,32,12));y=np.zeros((5,32,12));mask=np.zeros_like(y)
        free=np.zeros((32,12))
        for i in range(32):
            t=start+i
            a[:,i]=state[:4]
            p=prior[t]
            p[:4]=np.clip((w@state[:4,:,None])[:,:,0]+bias,0,1)
            p[4]=state[4]
            f=order[t,:3];q=order[t,3:6];targets=order[t,6:]
            influence=(cross[:,q[:,None],targets]**2).mean(2)/var[:,q]
            s=q[influence.argmax(1)];s[1]=s[3]=q[0]
            pick[t]=s
            free[i,f]=1
            mask[:,i,f]=1;mask[ix,i,s]=1
            y[:,i,f]=x[t,f];y[ix,i,s]=x[t,s]
            e=y[:,i]-mask[:,i]*p
            corrected=np.clip(p+(e[:,None]@weight)[:,0],0,1)
            post[t]=np.where(mask[:,i],y[:,i],corrected)
            state[:2]=post[t,:2];state[2:4]=p[2:4]+e[2:4];state[4]+=.1*e[4]
        dg,dh=update(a,y[:4],mask[:4])
        residual=(y-prior[start:start+32].transpose(1,0,2))*free
        de=residual.transpose(0,2,1)@residual;dc=free.T@free
        history.append((dg,dh,de,dc))
        g=g+dg;h=h+dh;errors=errors+de;counts=counts+dc
        if len(history)>32:
            u,v,b,c=history.pop(0)
            g-=u;h-=v;errors-=b;counts-=c
        w,bias=solve(g,h);cross=errors/(counts+16)
    return dict(prior=prior,post=post,pick=pick)

