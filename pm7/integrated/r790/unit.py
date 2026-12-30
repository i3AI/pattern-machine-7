import numpy as np
from pm7.integrated.r789.unit import Unit,clear,process,moments,match

def joint(old,new,starts):
    def score(P):
        total=0
        for (m,C),(n,D) in zip(old,new):
            total+=((m[P]-n)**2).sum(1)+((C[P[:,:,None],P[:,None,:]]-D)**2).sum((1,2))
        return total
    swaps=np.tile(np.arange(16),(121,1))
    a,b=np.triu_indices(16,1);t=np.arange(1,121)
    swaps[t,a]=b;swaps[t,b]=a
    def refine(q):
        for _ in range(32):
            i=score(q[swaps]).argmin()
            if not i:break
            q=q[swaps[i]]
        return q
    options=np.stack([refine(p) for p in starts])
    return options[score(options).argmin()]
