from itertools import permutations
import numpy as np
from ..r438.response import states,rows
from ..r434.network import Rule,inputs

def describe(last,blocks,raw=False):
    x=[];s=[]
    for y in blocks:
        h=inputs(last,y)
        x.append(h[:,1:])
        s.append(states(h,y)[int(raw)])
        last=y[-1]
    return np.stack(x),np.stack(s)

def learn(s):
    m=Rule(9,8)
    for a,b in zip(s,s[1:]):
        h=rows(a)
        m.add(h.T@h,h.T@b,8)
    return m.w[1:]

def align(source,target):
    eye=np.eye(8)
    equations=np.vstack([np.kron(a,eye)-np.kron(eye,b.T) for a,b in zip(source,target)])
    _,_,v=np.linalg.svd(equations,full_matrices=False)
    u,_,vt=np.linalg.svd(v[-1].reshape(8,8))
    return u@vt

def match(library,visits,raw=False):
    desc=[describe(x,y,raw) for x,y in visits]
    fits=[learn(s[:48]) for _,s in desc]
    candidates=[]
    for i,j,k in permutations(range(3)):
        t=align([library[i],library[j]],fits)
        errors=[]
        for idx,(x,s),(_,y) in zip((i,j),desc,visits):
            pred=x[48:]@(s[47:-1]@(t.T@library[idx]@t))
            errors.append(np.mean((pred-y[48:])**2))
        candidates.append((np.mean(errors),[i,j,k],t))
    return sorted(candidates,key=lambda a:a[0]),fits
