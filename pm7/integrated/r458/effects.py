import numpy as np
from ..r456.relations import paths,roll,norm

def project(x,w,mode):
    if mode=='Raw':return np.eye(48)
    if mode=='Variance':return np.linalg.svd(x-x.mean(0),full_matrices=False)[2][:24].T
    m=w.mean(0)
    f=m if mode=='Mean' else np.hstack(w-m)
    u,s,_=np.linalg.svd(f,full_matrices=False)
    return u[:,:24]*s[:24]

def projected_bank(x,w,p):
    z=norm(roll(x,w,4)@p)
    result=[]
    for j,prefix in enumerate(paths[:13]):
        ix=[paths.index(prefix+t) for t in paths[1:13]]
        result.append(np.einsum('ni,npi->np',z[:,j],z[:,ix])>.5)
    return np.stack(result,1)
