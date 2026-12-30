import numpy as np
from pm7.integrated.r589.stack import unit,emit
def fit_control(x,Y,h,y,R,t,mode):
    lower=[unit(x[:t-5,2*j:2*j+2],Y[:t-5,j],R[j]) for j in range(2)]
    upper=None if t<5120 else unit(h[1024:t-17],y[1024:t-17],R[2],mode)
    return lower,upper
def local(b):return b[:,:,:2].reshape(-1,4)
def predict(x,models):
    lower,upper=models
    h=np.stack([emit(x[:,j*2:j*2+2],m)[0] for j,m in enumerate(lower)],1)
    return h,emit(h,upper)[0] if upper else None
