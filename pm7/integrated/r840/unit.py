from pm7.integrated.r839.unit import vector,adjust,np

def forward(old,y,visible):
    W=old['saved'][-1,4,:,:25].copy()
    U=old['upper'][-1].copy()
    h=old['past'].copy()
    buf=np.vstack([old['tail'],np.where(visible,y-.5,0.)])
    Q=np.column_stack([buf[:-2],buf[1:-1],np.ones(len(y))])
    F=[];A=[];H=[]
    for i in range(0,len(y),16):
        u=vector(h)
        a=np.clip(U@u,-.5,.5)
        A.append(a);H.append(h.copy())
        for j in range(i,i+16):
            p=np.clip(.5+W@Q[j],0,1)
            F.append(p)
            adjust(W,Q[j],np.where(visible[j],y[j]-p,0.))
        count=visible[i:i+16].sum(0)
        act=buf[i+2:i+18].sum(0)/np.maximum(1,count)
        adjust(U,u,(act-a)*(count>0))
        h[0]=h[1];h[1]=act
    return dict(F=np.stack(F).reshape(-1,16,12),A=np.stack(A),H=np.stack(H),fast=W,slow=U,past=h,tail=buf[-2:],Q=Q)

def neighbors(z,mask,fallback):
    idx=np.arange(z.shape[1])[None,:,None]
    l=np.maximum.accumulate(np.where(mask,idx,-1),axis=1)
    a=np.take_along_axis(z,np.maximum(0,l),axis=1)
    return np.where(l<0,fallback,a)
def features(x,m,D):
    z=np.where(m,x-.5,0.)
    overall=z.sum((1,2),keepdims=True)/m.sum((1,2),keepdims=True)
    count=m.sum(1,keepdims=True)
    mean=np.where(count>0,z.sum(1,keepdims=True)/np.maximum(1,count),overall)
    left=neighbors(z,m,mean)
    right=neighbors(z[:,::-1],m[:,::-1],mean)[:,::-1]
    v=z.transpose(0,2,1);u=m.transpose(0,2,1)
    a=neighbors(v,u,overall).transpose(0,2,1)
    b=neighbors(v[:,::-1],u[:,::-1],overall)[:,::-1].transpose(0,2,1)
    common=np.stack(np.broadcast_arrays(1.,D['F']-.5,count/16,mean,overall,left,right,a,b),axis=-1)
    extra=np.stack(np.broadcast_arrays(D['A'],0.,D['A'].mean(1,keepdims=True),D['H'][:,1]),axis=1)
    return common,extra,.5+(left+right)/2

def repair(x,visible,teach,D):
    common,extra,local=features(x,visible,D)
    gram=np.zeros((4,10,10));cross=np.zeros((4,10))
    history=[];out=[];weights=[]
    for i,f in enumerate(D['F']):
        q=np.empty((4,16,12,10))
        q[:,:,:,:9]=common[i]
        q[:,:,:,9]=extra[i,:,None]
        w=np.linalg.solve(gram+np.eye(10)*.01*max(1,48*len(history)),cross[:,:,None])[:,:,0]
        weights.append(w)
        p=np.clip(f+np.einsum('ktji,ki->ktj',q,w),0,1)
        out.append(np.concatenate([p,f[None],local[i,None]]))
        a=q[:,teach[i]]
        err=x[i][teach[i]]-f[teach[i]]
        g=a.transpose(0,2,1)@a;c=a.transpose(0,2,1)@err
        gram+=g;cross+=c;history.append((g,c))
        if len(history)>128:
            g,c=history.pop(0);gram-=g;cross-=c
    return dict(P=np.stack(out),w=np.stack(weights),gram=gram,cross=cross,grams=np.stack([a for a,b in history]),crosses=np.stack([b for a,b in history]))

