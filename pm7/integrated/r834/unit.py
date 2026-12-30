import numpy as np

def key(x):
    return x.astype(np.int64)@(256**np.arange(x.shape[1]-1,-1,-1))

def distribution(X,T,n,prior):
    # Only training keys that occur need counts. Lookup returns all zeros on misses.
    P=np.broadcast_to(prior,(len(X),256))
    for l in range(1,X.shape[1]+1):
        ids=key(X[:,-l:])
        keys,inv=np.unique(ids[:n],return_inverse=True)
        count=np.zeros((len(keys)+1,256))
        np.add.at(count,(inv,T),1)
        j=np.searchsorted(keys,ids)
        found=np.r_[keys,-1][j]==ids
        D=count[np.where(found,j,len(keys))]
        P=D+8*P
        P/=P.sum(1,keepdims=True)
    return P

def group(X,Z,n):
    ids=key(X)
    names,first,counts=np.unique(ids[:n],return_index=True,return_counts=True)
    C=Z[first[np.argsort(-counts,kind='stable')[:32]]].copy()
    def assign(V):
        return (2*(V@C.T)-np.square(C).sum(1)).argmax(1)
    for _ in range(4):
        a=assign(Z[:n])
        H=np.eye(len(C))[a]
        m=H.sum(0)
        C=np.where(m[:,None]>0,(H.T@Z[:n])/np.maximum(1,m[:,None]),C)
    return assign(Z)

def decoder(a,T,prior):
    H=np.zeros((32,256))
    np.add.at(H,(a[:len(T)],T),1)
    H+=8*prior
    return H/H.sum(1,keepdims=True)

def predict(X,T):
    n=len(T)
    prior=(np.bincount(T,minlength=256)+1)/(n+256)
    lower=np.vstack([X[:,2:],X[:,:2]])
    prob=distribution(lower,T,n,prior)
    pair=group(lower,np.sqrt(prob),n)
    surface=group(lower,np.unpackbits(lower.astype('uint8'),axis=1).astype(float),n)
    labels=np.column_stack([pair[len(X):],pair[:len(X)]])
    visual=np.column_stack([surface[len(X):],surface[:len(X)]])
    back=distribution(X,T,n,prior)
    upper=group(labels,np.sqrt(distribution(labels,T,n,prior)),n)
    flat=group(X,np.sqrt(back),n)
    naive=group(visual,np.eye(32)[visual].reshape(len(X),64),n)
    codes=np.column_stack([upper,flat,naive,pair[:len(X)]])
    pred=[decoder(a,T,prior)[a[n:]] for a in codes.T]
    return np.stack(pred+[back[n:]],1),codes[n:],labels[n:],visual[n:]

