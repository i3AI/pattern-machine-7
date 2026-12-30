"""Frozen generator excerpts from 365, 356 and 352 with a common adapter."""
import numpy as np
from pm7.common_v1 import inputs
from pm7.lookahead_v1 import A
def advance(x,v,a):
    c,s=np.cos(.18),np.sin(.18)
    v=.91*v@np.array([[c,s],[-s,c]])+.3*a
    return x+v,v
def sound(seed):
    g=np.random.default_rng(seed)
    n=8192+64+4096
    def rot(d):return np.linalg.qr(g.normal(size=(d,d)))[0]@np.diag(g.choice([-1,1],size=d))
    def sensor():
        u=g.uniform(-1,1,(n,2))
        x=np.column_stack([u,g.normal(size=(n,6))])@rot(8)+g.normal(0,.025,(n,8))
        return u,x
    u,x=sensor();v,z=sensor()
    sound=g.normal(size=(n,4))
    core=(sound@rot(4)[:,:2])*(1+.6*u)
    echo=(sound@rot(4)[:,:2])*(1-.6*u)
    practice=[slice(0,8192),slice(8192,8256)]
    tests=[slice(8256,10304),slice(10304,n)]
    y=g.normal(0,.03,n)
    for tr,te in zip(practice,tests):
        main,weak=rot(2),rot(2)
        for i in (tr,te):
            y[i]+=(core[i]*((1+.6*v[i])@main.T)).sum(1)+.1*(echo[i]*(v[i]@weak.T)).sum(1)
    def prep(i):return (*inputs(x[i],sound[i],z[i]),y[i,None])
    return {'Sound':prep(practice[0])},[('Sound','Sound',prep(tests[0]))],(prep(practice[1]),prep(tests[1]))
def panel(seed):
    g=np.random.default_rng(seed)
    n=16384
    u=g.uniform(-1,1,(n,3));k=1+.6*u
    bg=g.normal(size=(n,5));v=g.normal(size=5)
    bg[-4096:]+=3*v/np.linalg.norm(v)
    mix=np.linalg.qr(g.normal(size=(8,8)))[0]
    x=np.column_stack([u,bg])@mix+g.normal(0,.04,(n,8))
    f=g.uniform(-1,1,(n,2));f[-4096:]=g.uniform(.6,1,(4096,2))
    y=np.stack([(k[:,j:j+2]*f).sum(1) for j in range(2)],1)+g.normal(0,.05,(n,2))
    def third(size):
        v=g.uniform(-1,1,(size,3))
        z=np.column_stack([v,g.normal(size=(size,5))])@mix+g.normal(0,.04,(size,8))
        action=g.uniform(-1,1,(size,2))
        response=((1+.6*v[:,[0,2]])*action).sum(1)+g.normal(0,.05,size)
        return (*inputs(z,action),response[:,None])
    def prep(i,j):return (*inputs(x[i],f[i]),y[i,j,None])
    return {k:prep(slice(j*4096,(j+1)*4096),j) for j,k in enumerate('AB')},[(k+tag,k,prep(sl,j)) for j,k in enumerate('AB') for tag,sl in [('',slice(8192,12288)),(' shift',slice(12288,None))]],(third(64),third(4096))
def flight(seed):
    g=np.random.default_rng(seed);n=2048
    def start():
        x=g.normal(0,.35,(n,2));v=g.normal(0,.15,(n,2))
        return x,v,x-v+g.normal(0,.04,x.shape),x+g.normal(0,.04,x.shape)
    x,v,p,q=start()
    a=A[g.integers(9,size=n)]
    P,Q=inputs(np.column_stack([p,q]),a)
    train={}
    for t in range(8):
        x,v=advance(x,v,a)
        e=g.normal(0,.01,x.shape);x+=e;v+=e
        y=x+g.normal(0,.04,x.shape)
        if t in (0,7):train['Near' if t==0 else 'Far']=(P,Q,y)
        a=np.zeros_like(a)
    x,v,p,q=start()
    angle=g.uniform(0,2*np.pi,n)
    goal=1.5*np.stack([np.cos(angle),np.sin(angle)],1)
    a=np.broadcast_to(A,(n,9,2))
    P,Q=inputs(np.repeat(np.column_stack([p,q]),9,axis=0),a.reshape(-1,2))
    actual=x[:,None];vel=v[:,None];z=actual;w=vel
    for t in range(8):
        z,w=advance(z,w,a if not t else 0)
        if t==0:near=z
    for t in range(8):
        actual,vel=advance(actual,vel,a if not t else 0)
        e=g.normal(0,.01,(n,1,2))
        actual+=e;vel+=e
    return train,[('Near','Near',(P,Q,near.reshape(-1,2))),('Far','Far',(P,Q,z.reshape(-1,2)))],goal,actual

def middle(seed):
    g=np.random.default_rng([seed,367,1])
    out=[]
    for n in (64,2048):
        x=g.normal(0,.35,(n,2));v=g.normal(0,.15,(n,2))
        history=np.column_stack([x-v+g.normal(0,.04,x.shape),x+g.normal(0,.04,x.shape)])
        if n==64:launch=A[g.integers(9,size=n)]
        else:
            launch=np.tile(A,(n,1));x,v,history=[np.repeat(z,9,0) for z in [x,v,history]]
        for t in range(4):
            x,v=advance(x,v,launch if t==0 else 0)
            if n==64:
                e=g.normal(0,.01,x.shape);x+=e;v+=e
        if n==64:x+=g.normal(0,.04,x.shape)
        out.append((*inputs(history,launch),x))
    return out
