import numpy as np
# Two banks: loop, pool, separate, frozen, recent, flat.
def fit(g):
    h=g/g[:,-1:,-1:]
    mu=h[:,-1,:-1]
    h=h[:,:-1,:-1]-mu[:,:,None]*mu[:,None,:]
    d=h.shape[-1]-12
    c=h[:,:d,:d];w=np.linalg.solve(c+.01*np.eye(d),h[:,:d,d:])
    q=np.linalg.eigh(w.transpose(0,2,1)@c@w)[1][:,:,-4:]
    w=w@q@q.transpose(0,2,1)
    return np.concatenate([w,(mu[:,None,d:]-mu[:,None,:d]@w)],1)
def stream(x):
    n=12;kind=np.arange(n)%6
    rates=np.repeat([1.,.75],6);rates[kind==4]=0
    raw=(kind==1)|(kind==5)
    last=np.full((n,2,12),.5)
    y=x.mean(1);prev=np.vstack([np.full((1,12),.5),y[:-1]])
    z=np.vstack([np.full((2,12),.5),x.reshape(-1,12)])
    history=np.hstack([z[:-2],z[1:-1]]).reshape(-1,8,24)
    wf=np.zeros((n,37,12));ws=np.zeros((n,25,12))
    wf[:,-1]=.5;ws[:,-1]=.5
    gf=np.zeros((n,49,49));gs=np.zeros((n,37,37))
    P=[];S=[];W=[];U=[];mean=np.full(12,.5)
    for start in range(0,len(x),32):
        W.append(wf);U.append(ws)
        a=np.ones((n,256,49));b=np.ones((n,32,37))
        for t in range(32):
            i=start+t
            b[:,t,:24]=last.reshape(n,24);b[:,t,24:36]=y[i]
            s=np.clip((b[:,t:t+1,:24]@ws[:,:24])[:,0]+ws[:,-1],0,1)
            context=s.copy();context[kind==2]=0;context[kind==5]=prev[i]
            r=a[:,8*t:8*t+8]
            r[:,:,:24]=history[i];r[:,:,24:36]=context[:,None];r[:,:,36:48]=x[i]
            p=np.clip(r[:,:,:36]@wf[:,:36]+wf[:,None,-1],0,1)
            last[:,0]=last[:,1];last[:,1]=p.mean(1);last[raw,1]=y[i]
            P.append(np.concatenate([p,np.broadcast_to(mean,(1,8,12))]))
            S.append(np.vstack([s,mean]))
        gf=gf*rates[:,None,None]+a.transpose(0,2,1)@a
        gs=gs*rates[:,None,None]+b.transpose(0,2,1)@b
        f=fit(gf);u=fit(gs)
        if start>=1536:
            f[kind==3]=wf[kind==3];u[kind==3]=ws[kind==3]
        wf,ws=f,u;mean=gf[0,-1,36:48]/gf[0,-1,-1]
    return dict(P=np.stack(P),S=np.stack(S),W=np.stack(W),U=np.stack(U))
