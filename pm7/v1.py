"""Shared predictive unit. Batch rows are independent learners."""
import numpy as np

class Unit:
    def __init__(self, batch, channels):
        d = 2*channels+1
        self.inv = np.tile(np.eye(d), (batch,1,1))
        self.weights = np.zeros((batch,d,channels))
        self.last = np.zeros((batch,channels))
        self.features = None
        self.forecast = self.last.copy()

    def step(self, message, target, observed):
        """Learn on the preceding features, then issue a fresh forecast."""
        if self.features is not None:
            ix = np.flatnonzero(observed)
            x = self.features[ix]
            p = self.inv[ix]
            w = self.weights[ix]
            v = (p @ x[...,None])[...,0]
            gain = v / (1 + (v*x).sum(1, keepdims=True))
            err = target[ix] - (x[:,None,:] @ w)[:,0]
            self.weights[ix] = w + gain[:,:,None]*err[:,None,:]
            self.inv[ix] = p - gain[:,:,None]*v[:,None,:]
        self.features = np.column_stack((message,self.last,np.ones(len(message))))
        self.last = message.copy()
        self.forecast = (self.features[:,None,:] @ self.weights)[:,0].clip(-1,1)
        return self.forecast

class Network:
    def __init__(self, batch, channels, mode='connected', period=4):
        self.fast = Unit(batch,channels)
        self.slow = None if mode=='fast' else Unit(batch,channels)
        self.mode = mode
        self.period = period
        self.tick = 0
        self.errors = np.ones((2,batch,channels))
        self.up = np.zeros((batch,channels))
        self.target = self.up.copy()
        self.valid = np.ones(batch,bool)

    def predict(self):
        fast = self.fast.forecast
        if self.slow is None:
            return fast, fast, np.zeros_like(fast), np.zeros_like(fast)
        slow = self.slow.forecast
        e = self.errors + .0001
        weight = e[0]/e.sum(0) if self.mode!='equal' else np.full_like(fast,.5)
        return fast + weight*(slow-fast), fast, slow, weight

    def observe(self, reading, visible):
        estimate,fast,slow,_ = self.predict()
        completed = np.where(visible[:,None],reading,estimate)
        if self.slow is not None:
            deviations = np.stack((fast-completed,slow-completed))
            self.errors[:,visible] += .02*(deviations[:,visible]**2-self.errors[:,visible])
            self.up += completed if self.mode=='parallel' else fast
            self.target += np.where(visible[:,None],reading,0)
            self.valid &= visible
            if (self.tick+1)%self.period==0:
                self.slow.step(self.up/self.period,self.target/self.period,self.valid)
                self.up.fill(0)
                self.target.fill(0)
                self.valid.fill(True)
        self.fast.step(completed,reading,visible)
        self.tick += 1
