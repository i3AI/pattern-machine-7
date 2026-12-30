"""370 physics with expanded independent draws and mixed outcomes only."""
import numpy as np
from pm7.common_v1 import inputs
from pm7.lookahead_v1 import A
from numpy.random import default_rng
N=24576

def flight(g):
    x=g.normal(0,.35,(N,2));v=g.normal(0,.15,(N,2))
    p=x-v+g.normal(0,.04,x.shape);q=x+g.normal(0,.04,x.shape)
    a=A[g.integers(9,size=N)]
    c,s=np.cos(.18),np.sin(.18)
    for i in range(8):
        v=.91*v@np.array([[c,s],[-s,c]])+(.3*a if i==0 else 0)
        x=x+v
        if i==0:near=x
    y=np.stack([near,x],1)
    return *inputs(np.column_stack([p,q]),a),y+g.normal(0,.04,y.shape)

def panel(g):
    u=g.uniform(-1,1,(N,3));k=1+.6*u
    x=np.column_stack([u,g.normal(size=(N,5))])@np.linalg.qr(g.normal(size=(8,8)))[0]
    f=g.uniform(-1,1,(N,2))
    y=np.stack([(k[:,j:j+2]*f).sum(1) for j in range(2)],1)
    return *inputs(x+g.normal(0,.04,x.shape),f),(y+g.normal(0,.05,y.shape))[:,:,None]

def sound(g):
    def rot(d):return np.linalg.qr(g.normal(size=(d,d)))[0]@np.diag(g.choice([-1,1],size=d))
    def sensor():
        u=g.uniform(-1,1,(N,2))
        return u,np.column_stack([u,g.normal(size=(N,6))])@rot(8)+g.normal(0,.025,(N,8))
    u,x=sensor();v,z=sensor();a=g.normal(size=(N,4))
    core=(a@rot(4)[:,:2])*(1+.6*u)
    echo=(a@rot(4)[:,:2])*(1-.6*u)
    def room():
        return (core*((1+.6*v)@rot(2).T)).sum(1)+.1*(echo*(v@rot(2).T)).sum(1)+g.normal(0,.03,N)
    return *inputs(x,a,z),np.column_stack([room(),room()])[:,:,None]
