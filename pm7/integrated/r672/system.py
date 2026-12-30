import numpy as np
from pm7.integrated.r671.system import Selector
from pm7.integrated.r670.system import System
from pm7.integrated.r669.system import new
def choose(B,A,O):
    sel=Selector(12)
    for row in B:sel.observe(row)
    g=(B.reshape(-1,12)-1.25).T@(O*A[:,:,None]).reshape(-1,6)/(4*len(B))
    return np.stack([(g*g).sum(1),sel.rank()[0]])
def make(k,w,picks):
    cache={};nets=[]
    for i,j in enumerate(picks):
        key=(int(j),i==3)
        if key not in cache:
            net=System(k+500,w)
            if i==3:net.net.i=4
            cache[key]=net
        nets.append(cache[key])
    return nets,{u:new(7,6) for u in cache.values()},new(w+1,6),new(4,6)
