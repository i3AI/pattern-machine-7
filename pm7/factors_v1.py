"""Shared sensory and action-effect factors. Arrays indexed by region first."""
import numpy as np

class Factors:
    def __init__(self,initial,mode):
        self.p=[initial.copy(),np.zeros((2,6,8)),np.zeros((6,32))]
        self.m=[np.zeros_like(a) for a in self.p]
        self.v=[np.zeros_like(a) for a in self.p]
        self.mode=mode
        self.t=0

    def read(self,x):
        w,h,b=self.p
        z=x@w
        return z,z@h,(z[0]*z[1])@b

    def gradients(self,x,next_x,y):
        w,h,b=self.p
        z,s,g=self.read(x)
        ds=(s-next_x)/len(y)
        dg=(g-y)/len(y)
        dz=(dg@b.T)*z[::-1]
        if self.mode=='adaptive':dz+=ds@h.transpose(0,2,1)
        if self.mode=='frozen':dz*=0
        return [x.transpose(0,2,1)@dz,z.transpose(0,2,1)@ds,(z[0]*z[1]).T@dg]

    def step(self,*args):
        self.t+=1
        for p,m,v,d in zip(self.p,self.m,self.v,self.gradients(*args)):
            m*=.9
            m+=.1*d
            v*=.999
            v+=.001*d*d
            p-=.02*(m/(1-.9**self.t))/(np.sqrt(v/(1-.999**self.t))+1e-8)
