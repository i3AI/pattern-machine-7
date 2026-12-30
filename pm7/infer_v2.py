"""Infer amplitudes by explaining a short observation history jointly."""
import numpy as np

class Evidence:
    def __init__(self):
        self.tail=None
    def observe(self,x,r):
        a=np.column_stack([x,r])
        if self.tail is not None:a=np.vstack([self.tail,a])
        self.tail=a[-7:]
        z=np.lib.stride_tricks.sliding_window_view(a,8,axis=0).transpose(0,2,1)
        self.x=z[:,:,:-1];self.r=z[:,:,-1]
    def infer(self,basis):
        a=self.x@basis
        gram=a.transpose(0,2,1)@a+.008*np.eye(basis.shape[1])
        rhs=a.transpose(0,2,1)@self.r[:,:,None]
        return np.linalg.solve(gram,rhs)[:,:,0],rhs[:,:,0]/gram.diagonal(axis1=1,axis2=2)
