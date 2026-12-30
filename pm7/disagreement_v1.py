"""Relative disagreement without outcome or reliability labels."""
import numpy as np

class Disagreement:
    def __init__(self):
        self.total=0.
        self.count=0
    def observe(self,taps):
        spread=np.std(taps)
        high=self.count>0 and spread*self.count>self.total
        self.total+=spread
        self.count+=1
        return int(high)
