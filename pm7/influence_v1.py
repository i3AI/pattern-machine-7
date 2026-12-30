"""Select persistent or action-responsive changes before external practice."""
import numpy as np

def selection(g,commands,rng):
    lag=g[:-1].T@g[1:]
    bank=np.linalg.eigh(lag+lag.T)[1][:,-2:][:,::-1]
    def response(a):
        v=a[:-1]@g[1:]
        return v/max(np.linalg.norm(v),1e-12)
    return np.column_stack([response(commands),response(rng.permutation(commands)),bank])
