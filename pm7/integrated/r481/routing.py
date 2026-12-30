import numpy as np

def ridge(x,y):
    return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y)

def partition(v):
    connected=np.abs(v@v.T)>=.8
    for i in range(len(v)):connected|=connected[:,i,None]&connected[None,i,:]
    return connected.argmax(1)

def directions(v,ids):
    out=[]
    for i in ids:
        block=v[ids==i]
        w=np.linalg.eigh(block.T@block)[1][:,-1]
        out.append(w*np.sign(w[np.abs(w).argmax()]))
    return np.stack(out)

def fit(h,x,y,seed):
    d=y.reshape(len(y),-1)
    forecast=ridge(h,x)
    err=x-h@forecast
    full=ridge(np.column_stack([h,x]),d)
    raw=ridge(x-x.mean(0),d-d.mean(0))
    residual=ridge(err-err.mean(0),d-d.mean(0))
    axes=[np.linalg.svd(a.reshape(8,8,8).transpose(1,0,2))[0][:,:,0] for a in (full[-8:],raw,residual)]
    ids=[partition(v) for v in axes]+[np.arange(8),np.zeros(8,int)]
    rand=np.random.default_rng([seed,481,1]).normal(size=(8,8))
    rand/=np.linalg.norm(rand,axis=1,keepdims=True)
    vec=np.stack([directions(v,g) for v,g in zip(axes,ids)]+[rand,directions(axes[0],ids[4])])
    weights=[]
    for k,w in enumerate(vec):
        q=(err if k==2 else x)@w.T
        weights.append(np.stack([ridge(np.column_stack([h,q[:,i]]),y[:,i]) for i in range(8)]))
    return dict(ids=np.array(ids),vec=vec,weights=np.stack(weights),forecast=forecast,full=full,prior=ridge(h,d))

def predict(model,h,x):
    m=np.einsum('ni,kji->nkj',x,model['vec'])
    m[:,2]-=(h@model['forecast'])@model['vec'][2].T
    w=model['weights']
    out=np.einsum('nh,kjhd->nkjd',h,w[:,:,:-1])+m[:,:,:,None]*w[None,:,:, -1]
    direct=(np.column_stack([h,x])@model['full']).reshape(-1,8,8)
    past=(h@model['prior']).reshape(-1,8,8)
    return m,np.concatenate([out,direct[:,None],past[:,None]],1)
