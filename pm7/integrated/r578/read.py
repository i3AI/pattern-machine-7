import numpy as np
from pm7.integrated.r560.project import solve
def new_reader(x,teachers):
    v=np.zeros_like(x)
    for t in range(1,len(x)):v[t]=.94*v[t-1]+np.sqrt(1-.94**2)*x[t-1]
    f=np.c_[x,v,(x[:,:,None]*v[:,None,:]).reshape(len(x),-1)]
    # At the first scored decision all 64 teaching pairs have matured.
    out=f[79:]@solve(f[:64].T@f[:64],f[:64].T@teachers)
    return out,v

