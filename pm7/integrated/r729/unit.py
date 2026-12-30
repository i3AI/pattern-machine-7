from pm7.integrated.r728.unit import Memory
import numpy as np
def center(x):return x-x.mean(0)
def quadratic(x):
    i,j=np.triu_indices(12)
    a=x.reshape(-1,16,12)
    return center(((a.transpose(0,2,1)@a)[:,i,j]-16*(i==j))/np.where(i==j,np.sqrt(2),1)/4)
def score(p,z):
    a=center(p)
    s=((a.T@a)*(z.T@z)).sum()/(len(a)-1)
    return (a*z).sum()/np.sqrt(s) if s>0 else 0.
class Recognizer(Memory):
    def __init__(self,w,h,kind):
        super().__init__(w,h,kind)
        self.traces=np.zeros((3,78,6));self.streak=0
    def route(self,x,y):
        z=center(y.sum(2).reshape(-1,6)/4)
        f=quadratic(x)
        if not self.slots:j=self.open()
        else:
            scores=[]
            for i,u in enumerate(self.slots):
                p=u.issue(x.reshape(-1,16,12))[0][:,0].sum(1)/4 if self.kind=='live' else f@self.traces[i]
                scores.append(score(p,z))
            self.streak=self.streak+1 if max(scores)<2 else 0
            j=int(np.argmax(scores))
            if len(scores)<3 and self.age[len(scores)-1]>=96 and self.streak>=2:
                j=self.open();self.streak=0
        if self.kind!='live':
            self.traces[j]+=f.T@(np.roll(z,1,0) if self.kind=='broken' else z)
        return j
