"""Compare competing forecasts against observed arrivals."""
import numpy as np
from .relation_v1 import average
from .phase_v1 import fit

def alternatives(x,lags=(16,112)):
    return np.stack([np.pad(x,((d,0),(0,0)))[:len(x)] for d in lags],1)

def compare(pred,y,window=32):
    cost=average(((pred-y[:,None,:])**2).mean(2),window)
    return np.where(cost[:,0]<=cost[:,1],1.,-1.),cost

def pooled(x,y,tr,lags=(16,112)):
    z=alternatives(x,lags)
    w=fit(z[tr].reshape(-1,x.shape[1]),np.repeat(y[tr],len(lags),axis=0))
    return z,z@w,w
