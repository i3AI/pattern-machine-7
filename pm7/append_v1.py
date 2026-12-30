"""Expand a message only after improvement on later measurements."""
import numpy as np

class Append:
    def __init__(self,net):
        self.first=net.bases[1][:,:1]
        self.basis=None
        self.accepted=-1
        self.checks=[]
        self.gains=[]
        self.propose(net)
    def propose(self,net):
        q=np.linalg.qr(self.first,mode='complete')[0][:,1:]
        c=net.cross-np.outer(net.left,net.right)/net.n
        v=q@np.linalg.eigh(q.T@(c+c.T)@q)[1][:,-1]
        if self.basis is not None and v@self.basis[:,1]<0:v=-v
        self.basis=np.column_stack([self.first,v])
    def assess(self,b,net,r,x,old,new):
        if self.accepted>=0:return
        def loss(u,z):
            return (r-np.sum((x@u)*z,axis=1))**2
        self.gains.append(np.mean(loss(self.first,old)-loss(self.basis,new)))
        if len(self.gains)==32:
            gain=np.mean(self.gains)
            threshold=.001+3*np.std(self.gains,ddof=1)/np.sqrt(32)
            self.checks.append([b,gain,threshold])
            self.gains=[]
            if gain>threshold:self.accepted=b
            else:self.propose(net)
