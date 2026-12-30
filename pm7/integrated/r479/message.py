import numpy as np

def principal(cov,k):
    _,v=np.linalg.eigh(cov)
    basis=v[:,-k:][:,::-1]
    return basis*np.sign(basis[np.abs(basis).argmax(0),np.arange(k)])

def fit(x,y):
    mx=x.mean(0);my=y.mean(0)
    z=x-mx
    return mx,np.linalg.solve(z.T@z+np.eye(x.shape[1]),z.T@(y-my)),my

def encode(hist,f):
    mx,w,my,v,p=f
    wide=(hist-mx)@w+my
    return [(wide-my)@p,(hist-mx)@v,wide]

def update(s):
    # s ends at the latest observation. A completed origin needs seven past and four future values.
    x=np.lib.stride_tricks.sliding_window_view(s[:-4],8,axis=0).transpose(0,2,1).reshape(-1,64)
    y=np.column_stack([s[7+h:len(s)-4+h] for h in [1,2,4]])
    mx,w,my=fit(x,y)
    cov=(x-mx).T@(x-mx)
    return mx,w,my,principal(cov,8),principal(w.T@cov@w,8)
