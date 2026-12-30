"""Group learned response directions by validation loss."""
from itertools import combinations
import numpy as np
from .common_v1 import Common,products,augment
from .phase_v1 import fit

def projection(net,group):
    return np.linalg.svd(np.column_stack([net.tasks[k].W for k in group]),full_matrices=False)[0][:,:2]

def predict(net,key,u,p,q):
    return np.einsum('nij,ni->nj',((p@u)@(u.T@net.tasks[key].W)).reshape(len(p),9,-1),q)

def merge(net,validation):
    def loss(key,u):
        p,q,y=validation[key]
        return ((predict(net,key,u,p,q)-y)**2).sum()/(y*y).sum()
    base={k:loss(k,projection(net,[k])) for k in net.tasks}
    pairs=list(combinations(net.tasks,2))
    costs=[]
    for pair in pairs:
        u=projection(net,pair)
        costs.append(sum(loss(k,u)-base[k] for k in pair))
    return pairs,costs

def bank(net,pair):
    groups=[pair]+[(k,) for k in net.tasks if k not in pair]
    return groups,[projection(net,g) for g in groups]

def representation(U,subset):
    return np.column_stack([U[i] for i in subset])

def features(p,q,u):
    return products(augment(p@u),q)

def choose(data,bank):
    p,q,y=data
    options=[*combinations(range(4),1),*combinations(range(4),2)]
    errors=[]
    for subset in options:
        z=features(p,q,representation(bank,subset))
        errors.append(((z[32:]@fit(z[:32],y[:32])-y[32:])**2).sum())
    return options[np.argmin(errors)],errors
