"""Learn orientation from sensor changes following known commands."""
import numpy as np

def rotate(x,c,s):
    return np.array([x[0]*c-x[1]*s,x[0]*s+x[1]*c])

class Motor:
    def __init__(self,mode):
        self.mode=mode
        self.history=np.zeros((128,2))
        self.c,self.s=1.,0.
    def estimate(self,x,reference=None):
        if reference is not None:
            assert self.mode=='Known'
            self.c,self.s=reference
        return rotate(x,self.c,-self.s)
    def command(self,state,goal,random):
        if self.mode in ('Probe','Mix') and random is not None:return random
        delta=goal-.94*state
        return delta/max(1.,2*np.hypot(*delta))
    def learn(self,t,x,a,y,random):
        if self.mode in ('Known','Fixed'):return
        d=y-.94*x
        self.history[t%128]=[a@d,a[0]*d[1]-a[1]*d[0]] if random or self.mode!='Probe' else 0
        if (t+1)%8==0:
            c,s=self.history.sum(0)
            n=np.hypot(c,s)
            if n>1e-10:self.c,self.s=c/n,s/n
