import numpy as np
def inverse(m):
    return np.linalg.solve(m.T@m+.1*np.eye(16),m.T)
def act(h,r,m,W,bank):
    if h==6:return np.zeros(len(m))
    if h<4:
        u=r@W
        return u/max(1,np.linalg.norm(u))
    if h==4:
        v=m@r
        bank=(v/max(np.linalg.norm(v),1e-14))[None]
    effects=bank@m
    step=np.clip((effects@r)/(.1+(effects**2).sum(1)),-1,1)
    j=(((step[:,None]*effects-r)**2).sum(1)+.1*step**2).argmin()
    return step[j]*bank[j]

