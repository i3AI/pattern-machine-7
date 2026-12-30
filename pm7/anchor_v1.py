"""Rebuild a sensory translation on a bounded buffer of completed measurements."""
import numpy as np
from .phase_v1 import fit
from .address_v1 import private

def refresh(raw,smoothed,teacher,previous,first,rng):
    mu,v=private(raw,len(raw))
    if previous is not None:
        a,_,b=np.linalg.svd(v.T@previous)
        v=v@a@b
    def link(basis,target):
        x=smoothed@basis
        m=x.mean(0);n=target.mean(0)
        return dict(v=basis,m=m,n=n,w=fit(x-m,target-n))
    anchor=link(v,teacher)
    if first is None:first=anchor
    return [anchor,dict(first,v=v),first,link(first['v'],teacher),
            link(np.eye(len(mu)),teacher),link(v,rng.permutation(teacher))]

def translate(x,model):
    return (x@model['v']-model['m'])@model['w']+model['n']
