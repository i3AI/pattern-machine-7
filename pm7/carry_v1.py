"""Streaming sensory subspace with optional transport of compact readouts."""
import numpy as np

class Carry:
    def __init__(self,width):
        self.width=width
        self.factor=self.frame=None
        self.moved=[]
        self.aligned=[]
    def add(self,device):
        x=device.directions()
        if self.factor is not None:x=np.column_stack([self.factor,x])
        u,s,_=np.linalg.svd(x,full_matrices=True)
        frame=u[:,:self.width]
        self.s=np.zeros(self.width)
        self.s[:min(self.width,len(s))]=s[:self.width]
        self.factor=frame*self.s
        if self.frame is not None:
            a,_,b=np.linalg.svd(frame.T@self.frame)
            new=frame@a@b
            assert np.linalg.norm(new-self.frame)<=np.linalg.norm(frame-self.frame)+1e-8
            frame=new
            overlap=frame.T@self.frame
            for w in self.moved:
                w[:-1]=overlap@w[:-1]
        self.frame=frame
        w=device.solve(frame).reshape(-1,3)
        self.moved.append(w.copy())
        self.aligned.append(w.copy())
