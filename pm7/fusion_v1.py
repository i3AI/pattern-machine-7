"""Combine independent evidence and top-down share by delayed external error."""
from collections import deque
import numpy as np

class Fusion:
    def __init__(self):
        self.stats=np.zeros((2,2))
        self.xx=np.zeros((2,3,3))
        self.xy=np.zeros((2,3))
        self.n=np.zeros(2)
        self.queue=deque()
    def step(self,quality,sensor,prior,c,y):
        q=int(quality)
        a,b=self.stats[q]
        weight=np.clip(a/b,0,1) if b>1e-12 else .5
        x=np.array([1,sensor,prior])
        half=(sensor+prior)/2
        direct=half
        if self.n[q]:
            direct=np.clip(half+x@np.linalg.solve(self.xx[q]+.001*self.n[q]*np.eye(3),self.xy[q]),0,1)
        pred=np.array([sensor+weight*(prior-sensor),sensor,prior,half,direct,.5])
        # Simulation delivers this stored outcome only after eight further predictions.
        self.queue.append((q,x,c,y))
        if len(self.queue)>8:
            j,z,u,target=self.queue.popleft()
            d=u[1]-u[0]
            r=target-u[0]-z[1]*d
            diff=(z[2]-z[1])*d
            self.stats[j]=.97*self.stats[j]+np.array([diff@r,diff@diff])
            self.xx[j]=.97*self.xx[j]+(d@d)*np.outer(z,z)
            self.xy[j]=.97*self.xy[j]+z*(d@(r-.5*diff))
            self.n[j]=.97*self.n[j]+1
        return pred,weight
