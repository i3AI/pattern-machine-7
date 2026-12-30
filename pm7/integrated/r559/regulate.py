import numpy as np
from pm7.integrated.r548.state import keys
from pm7.integrated.r556.bridge import fit
def practice(a,changes):
    return fit(keys[a],changes)
def choose(messages,goal,model):
    maps=np.broadcast_to(model,(len(messages),8,16)).copy()
    maps[-1]*=-1
    prev=np.zeros((len(maps),16))
    for x,q in zip(messages.transpose(1,0,2),goal):
        options=.8*prev[:,None]+keys@maps
        scores=(options+x[:,None])@q
        a=((scores-.04)**2).argmin(1)
        a[-2]=16
        current=options[np.arange(len(a)),a%16]
        current[-2]=0
        yield a,current+x,prev,scores
        prev=current

