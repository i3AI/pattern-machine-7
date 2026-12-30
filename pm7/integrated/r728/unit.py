import numpy as np
from pm7.integrated.r727.unit import Unit
class Memory:
    def __init__(self,w,h,kind):
        self.w=w;self.h=h;self.kind=kind;self.slots=[]
        self.age=np.zeros(3,int);self.means=np.zeros((3,6));self.active=0
    def open(self):
        i=len(self.slots)
        self.slots.append(Unit(self.w[i],self.h[i],self.slots))
        return i
    def issue(self,x):
        if not self.slots:return np.zeros((*x.shape[:2],2,6))
        return self.slots[self.active].issue(x)[0][:,:2].transpose(0,2,1,3)
    def route(self,x,y):
        if not self.slots:return self.open()
        if self.kind=='one':return 0
        target=y.sum(2)
        loss=[]
        for i,u in enumerate(self.slots):
            p=(self.means[i]*16 if self.kind=='means' else u.issue(x.reshape(-1,16,12))[0][:,0].sum(1).reshape(target.shape))
            loss.append(((p-target)**2).sum())
        if len(loss)<3 and self.age[len(loss)-1]>=96 and min(loss)>.90*(target**2).sum():return self.open()
        return int(np.argmin(loss))
    def train(self,x,y):
        j=self.route(x,y);self.active=j
        self.means[j]=(self.means[j]*self.age[j]+len(y)*y.mean((0,1,2)))/(self.age[j]+len(y))
        self.age[j]+=len(y)
        for a,b in zip(x,y):self.slots[j].learn(a,b)
        return j
