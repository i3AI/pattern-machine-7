"""Bounded memory of recent key and outcome pairs. Each row is an episode."""
import numpy as np

class Episodes:
    def __init__(self, capacity, width, outputs):
        self.keys = np.empty((capacity,width))
        self.values = np.empty((capacity,outputs))
        self.cursor = self.size = 0

    def add(self, key, outcome):
        self.keys[self.cursor] = key
        self.values[self.cursor] = outcome
        self.cursor = (self.cursor+1)%len(self.keys)
        self.size = min(self.size+1,len(self.keys))

    def predict(self, query, neighbors=16):
        if not self.size:
            raise ValueError('No episodes yet')
        x = self.keys[:self.size]
        d = (x*x).sum(1) - 2*query@x.T
        n = min(neighbors,self.size)
        idx = np.argpartition(d,n-1,axis=1)[:,:n]
        return self.values[idx].mean(1)

class LinearFuture:
    def __init__(self, x, y):
        self.mean = x.mean(0)
        self.offset = y.mean(0)
        f = x-self.mean
        self.weights = np.linalg.solve(f.T@f+np.eye(f.shape[1]), f.T@(y-self.offset))

    def predict(self, q):
        return (q-self.mean)@self.weights+self.offset
