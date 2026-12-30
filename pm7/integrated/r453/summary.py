import numpy as np

def moments(y,lag):
    return (y[:,:-lag].transpose(0,2,1)@y[:,lag:]/(y.shape[1]-lag)).reshape(len(y),64)

def features(y):
    mean=y.mean(1);prod=moments(y,1)
    x=np.concatenate([np.ones((*y[:,:-1].shape[:2],1)),y[:,:-1]],2)
    xt=x.transpose(0,2,1)
    fit=np.linalg.solve(xt@x+.063*np.eye(9),xt@y[:,1:])
    return dict(Mean=mean,Slopes=fit[:,1:].reshape(len(y),64),Products=prod,
                Joint=np.column_stack([mean,prod]),Affine=fit.reshape(len(y),72),Raw=y.reshape(len(y),512))

def scale(x,train):
    return (x-train.mean(0))/np.maximum(1e-6,train.std(0))

def fit(x,t):
    return np.linalg.solve(x.T@x+.01*len(x)*np.eye(x.shape[1]),x.T@t)

def encode(f,n=2048):
    out={'Mean':f['Mean']}
    t=f['Joint'][1:n];t=scale(t,t)
    for k,v in f.items():
        if k=='Mean':continue
        x=scale(v,v[:n-1]);w=fit(x[:n-1],t)
        _,_,vt=np.linalg.svd(x[:n-1]@w,full_matrices=False)
        out[k]=x@(w@vt[:8].T)
    j=scale(f['Joint'],f['Joint'][:n-1])
    out['PCA']=j@np.linalg.svd(j[:n-1],full_matrices=False)[2][:8].T
    out['Random']=j@np.random.default_rng(453).normal(size=(72,8))
    out['Wide joint']=f['Joint'];out['Wide raw']=f['Raw']
    return out
