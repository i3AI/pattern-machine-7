import numpy as np
from pm7.integrated.r796.unit import Wide,Frame,embed,decode,chain,read

def votes(m):
    M=np.column_stack([m,-np.ones(len(m),int)])[:,m]
    overlap=(M>=0)&(M.transpose(1,0,2)>=0)
    shared=overlap.sum(2)
    agree=((M==M.transpose(1,0,2))&overlap).sum(2)
    return (shared>=8)&(agree>=.9*shared)&~np.eye(len(m),dtype=bool)
def choose(m):
    return votes(m).sum(1)>(len(m)-1)/2
def frame(m,group,mean,one):
    z=embed(m[group],-1) if group.any() else np.zeros((m.shape[1],2))
    f=Frame(z,m)
    x,p,y=one
    def err(M):return ((read(x,M,mean)-y)**2).mean((1,2))
    d=err(f.decode(p))-err(chain(p,m))
    gate=np.array([d[p[:,0,0]==a].mean()>.01 for a in range(len(m))])
    return f,gate
