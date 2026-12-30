import numpy as np
from pm7.integrated.r749.unit import responses,group,infer,kernel,posterior
def features():
    def modes(n):
        z=np.cos(np.pi*(np.arange(14)[:,None]+.5)*np.arange(n)/14)
        return z/np.linalg.norm(z,axis=0)
    return np.einsum('ij,kl->ikjl',modes(8),modes(9)).reshape(196,72)
def prepare(k,images,visible):
    U=features();C=U.T@U/len(U)
    F=np.eye(72)/np.trace(C);mu=images[:24].mean(0)
    scale=np.sqrt(((images[:24]-mu)**2).mean())
    coeff=np.stack([posterior(F,U[i],(a[i]-mu[i])/scale)[0] for a,i in zip(images[:216],visible)])
    B=coeff[24:];R=responses(B@U.T)
    g,cut,d=group(R,k)
    return (mu,kernel(coeff[:24],C),F,C),B,U,R,g,scale
def query(state,shuffle,labels,obs,index,fam):
    initial,B,U,R,g,scale=state
    mu=initial[0]
    answers=infer(initial,B,U,R,g,shuffle,labels,U[index],(obs-mu[index])/scale,fam)
    p=np.stack([U@b*scale+mu for b,w in answers])
    return p,[w for b,w in answers]

