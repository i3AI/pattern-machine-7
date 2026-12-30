"""Fixed causal history interface for the repeated relation learner."""
import numpy as np
from .relation_v1 import average,relation

def taps(x,delays=(0,32,64,96,128)):
    return np.column_stack([np.pad(x,((d,0),(0,0)))[:len(x)] for d in delays])

def products(x,y):
    return average((x[:,:,None]*y[:,None,:]).reshape(len(x),-1))
