"""Maintain a persistent belief over predictors using observed errors."""
import numpy as np
from .v1 import Unit

class Switch:
    def __init__(self,seeds):
        self.n=len(seeds)
        self.units=Unit(2*self.n,8)
        self.units.weights[:]=np.concatenate([np.random.default_rng([int(s),303]).normal(0,.01,(2,17,8)) for s in seeds])
        self.prob=np.full((self.n,2),.5)

    def predict(self):
        return self.units.forecast.reshape(self.n,2,8)

    def observe(self,v,train,route=None):
        if route is None:
            loss=((self.predict()-v[:,None])**2).mean(-1)
            post=self.prob*np.exp(-loss/.02)
            post/=post.sum(1,keepdims=True)
            route=post.argmax(1)
            self.prob=.92*post+.04
        update=train[:,None]&(route[:,None]==np.arange(2))
        x=np.repeat(v,2,axis=0)
        self.units.step(x,x,update.ravel())
