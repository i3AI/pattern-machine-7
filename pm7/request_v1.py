"""Compete by estimated benefit or local error, using only past outcomes."""
import numpy as np

class Request:
    def __init__(self,benefit=True):
        self.benefit=benefit
        self.value=np.zeros(2)
    def bids(self,commands):
        return commands**2*self.value
    def observe(self,commands,local,prediction,actual,selected):
        sample=((local-actual)/commands)**2
        if self.benefit:
            sample-=((prediction-actual)/commands)**2
            self.value[selected]+=(sample[selected]-self.value[selected])/16
        else:
            self.value+=(sample-self.value)/16
