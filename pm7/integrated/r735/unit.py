from pm7.integrated.r734.unit import Reader,bias
from pm7.integrated.r727.unit import mix
import numpy as np
class Policy:
    def __init__(self,n):
        self.bank=Reader(0,n);self.joint=Reader(2,n)
        self.g=np.zeros((n,n))
    def issue(self,p,state,j):
        self.bank.issue(None,p,None,state)
        f=self.joint.issue(None,p,None,state)
        d=self.g.diagonal()
        if j==0:w=mix(self.g)
        elif j==1:w=np.eye(len(d))[d.argmin()]
        elif j==2:w=1/(.01+d)
        elif j==3:w=np.ones(len(d))
        else:return f,np.zeros(len(d))
        w=w/w.sum()
        return np.tensordot(w,self.bank.p,axes=1),w
    def learn(self,a,y):
        e=self.bank.p[:,a]-y
        self.g=.85*self.g+e@e.T
        self.bank.learn(a,y);self.joint.learn(a,y)
