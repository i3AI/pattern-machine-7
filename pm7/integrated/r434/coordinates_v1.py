"""Joint approximate diagonalization of block statistics by plane rotations."""
import numpy as np

def axes(matrices):
    a=matrices.copy()
    d=a.shape[1]
    v=np.eye(d)
    for _ in range(12):
        for i in range(d):
            for j in range(i+1,d):
                x=a[:,i,i]-a[:,j,j];y=2*a[:,i,j]
                angle=.25*np.arctan2(2*(x@y),x@x-y@y)
                c,s=np.cos(angle),np.sin(angle)
                r=np.array([[c,-s],[s,c]])
                a[:,:,[i,j]]=a[:,:,[i,j]]@r
                a[:,[i,j],:]=r.T@a[:,[i,j],:]
                v[:,[i,j]]=v[:,[i,j]]@r
    return v

def discover(x,y):
    w=np.linalg.solve(x.transpose(0,2,1)@x+.001*x.shape[1]*np.eye(x.shape[2]),x.transpose(0,2,1)@y)
    diff=w-w.mean(0)
    return axes(diff.transpose(0,2,1)@diff),axes(y.transpose(0,2,1)@y/y.shape[1]),w
