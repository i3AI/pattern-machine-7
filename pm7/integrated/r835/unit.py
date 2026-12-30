from pm7.integrated.r834.unit import *
def encode(old,queries):
    end=15360;n=4096
    T=old[end-n:end]
    counts=np.bincount(T,minlength=256)
    prior=(counts+1)/(n+256)
    targets=np.arange(end-n,end)
    def context(d):
        return np.column_stack([old[targets-d-1],old[targets-d]])
    X=np.vstack([context(1),queries])
    Z=np.sqrt(distribution(X,T,n,prior))
    pair=group(X,Z,n)
    surface=group(X,np.unpackbits(X,axis=1).astype(float),n)
    freq=np.minimum(31,np.floor(2*np.log2(1+counts[X[:,1]]))).astype(int)
    # Score the same lag-one contexts through each later-lag table.
    extra=[np.sqrt(distribution(np.vstack([context(d),X]),T,n,prior)[n:]) for d in (4,8)]
    multi=group(X,np.hstack([Z,*extra]),n)
    return np.column_stack([multi,pair,surface,freq,X[:,1],key(X)]),T,prior

def decode(code,T,prior,selected,true):
    # Compress the occupied keys of the two identity controls for storage.
    rec=[];tables=[]
    for a in code.T:
        names,inv=np.unique(a,return_inverse=True)
        z=inv[len(T):]
        h=np.zeros((len(names),256))
        np.add.at(h,(inv[:len(T)],T),1)
        h+=8*prior;h/=h.sum(1,keepdims=True)
        tables.append((h,z))
        denom=np.bincount(z[selected],minlength=len(h))
        numer=np.bincount(z[selected],weights=true,minlength=len(h))
        rec.append(((numer+4*true.mean())/(denom+4))[z])
    return tables,np.stack(rec,1)
