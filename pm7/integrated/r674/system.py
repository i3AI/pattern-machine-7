import numpy as np
class Belief:
    def __init__(self):
        self.bins=np.ones((3,10,2));self.total=np.ones(2);self.effect=np.zeros((2,6))
        self.past=[1.25]*5
    def read(self,short,long):
        old=np.r_[self.past,long]
        self.past=old[-5:].tolist()
        return np.digitize(np.stack([short,old[4:8],old[:4]],1),np.arange(.25,2.26,.25))
    def learn(self,idx,full,high,out):
        for (j,k,_),b,y,v in zip(idx,full,high,out):
            self.bins[int(b),j,y]+=1;self.bins[2,k,y]+=1;self.total[y]+=1;self.effect[y]+=v
    def predict(self,idx,full):
        c=self.bins[full.astype(int),idx[:,0]]
        p=self.bins[2,idx[:,1]];r=self.bins[2,idx[:,2]]
        def high(v):return v[:,1]/v.sum(1)
        u=high(c);v=high(p)
        prob=np.stack([high(c*p/self.total),u,v,(u+v)/2,high(c*r/self.total)],1)
        means=self.effect/(self.total[:,None]-1)
        return prob,means[0]+prob[:,:,None]*(means[1]-means[0])
