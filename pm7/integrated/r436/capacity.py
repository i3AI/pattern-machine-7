"""Keep every forecast mechanism of r435. Fork only after the complete baseline."""
from copy import deepcopy
import numpy as np
from ..r435.network import Lifetime
from ..r434.network import inputs
from ..r434.recruit_v2 import fit

def expanded(net):
    new=deepcopy(net)
    new.fast.reader.bank.capacity=56
    return new

def observe(net,y,record):
    c=net.fast;bank=c.reader.bank
    x=inputs(c.previous,y)
    recent=x@fit(list(bank.history)[-2:],8).w
    n=len(bank.models)
    _,_,_,s,d=net.trial(y,record)
    if record:
        d=dict(x=x[0],target=y[0],pred=x[0]@d['fast'],weights=d['fast'],
               recent=recent[0],count=n)
    return [s[1],s[0],((recent-y)**2).mean(),len(bank.models)],d
