from pm7.integrated.r837.unit import restore,np,advance

def update(W,q,y,m,p,rates):
    W+=((y-p)*m*rates[:,None])[:,:,None]*(q/(1+q@q))

def life(base,x,m,probes,k):
    W=np.repeat(base.fast[None],6,0)
    buf=np.vstack([base.raw[-2:],np.where(m,x-.5,0.)])
    X=np.column_stack([buf[:-2],buf[1:-1],np.ones(len(x))])
    obs=np.where(m,x,0.)
    r=np.random.default_rng([838,k,1])
    memory=np.zeros(256,int)
    pred=[];test=[];logs=[];saved=[]
    for i,q in enumerate(X):
        p=np.clip(.5+W@q,0,1)
        pred.append(p)
        replay=i>=8 and i%4==3
        def loss(idx):
            z=np.clip(.5+X[idx]@W[:3].transpose(0,2,1),0,1)
            return (np.square(z-obs[idx])*m[idx]).sum(2)/m[idx].sum(1)
        if replay:
            ids=memory[r.choice(min(i,256),8,replace=False)]
            before=loss(ids)
        update(W,q,obs[i],m[i],p,np.array([.35,.35,.35,.175,.35,0]))
        if replay:
            harm=loss(ids)-before
            chosen=ids[[harm[0].argmax(),0,ids.argmax()]]
            logs.append(np.r_[i,ids,chosen,harm.ravel()])
            for j,l in enumerate(chosen):
                h=X[l]
                a=np.clip(.5+W[j]@h,0,1)
                W[j]+=np.outer((obs[l]-a)*m[l],.35*h/(1+h@h))
        a=i if i<256 else r.integers(i+1)
        if a<256:memory[a]=i
        if (i+1)%4608==0:
            saved.append(W.copy())
            test.append(np.stack([np.clip(.5+f@W.transpose(0,2,1),0,1).transpose(1,0,2) for f in probes[len(test)]]))
    return dict(P=pred,Q=X,obs=obs,logs=logs,test=test,history=saved,memory=memory,W=W,tail=buf[-2:])
