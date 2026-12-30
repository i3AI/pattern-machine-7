import numpy as np
from pm7.integrated.r532.clocks import route,merge
from pm7.integrated.r531.channel import directions,pack
from pm7.integrated.r529.scale import unit,local,patches
def remove(x,w):
    return x-w[:,None,None,:]*np.einsum('thwc,tc->thw',x,w)[...,None]
def network(x,k):
    axes=np.array(list(directions(x,k)))
    d=axes[:,0];z,h,fast=route(x,d,k)
    f=fast[3::4]
    prev=np.zeros_like(f);prev[1:]=f[:-1]
    slow=[x[::4],remove(x[::4],d[::4]),x[::4]-prev,remove(x[::4],axes[::4,3])]
    paths=[(z,h,d)];pred=[];messages=[]
    for a in slow:
        v=np.array(list(directions(a,k)))[:,0]
        b,y,m=route(a,v,k)
        paths.append((b,y,v));pred.append(merge(f,m,v));messages.append(m)
    prior=np.zeros_like(x);prior[4:]=np.repeat(messages[1][:-1],4,0)
    corrected=x-prior
    w=np.array(list(directions(corrected,k)))[:,0]
    z=(.5+np.einsum('thwc,tc->thw',corrected,w)).clip(0,1)
    h=[];probe=[];read=[]
    for t,(out,_,B) in enumerate(unit(z,1,1,k,0)):
        h.append(out)
        if t%4==3:
            pair=(.5+x[t-1:t+1]@w[t]).clip(0,1)
            a,b=patches(pair)
            p,_=local(a,pair[1],b,B)
            probe.append((p-.5)[...,None]*w[t]);read.append((pair,p))
    h=np.array(h);paths.append((z,h,w))
    withdraw=(h[3::4]-.5)[...,None]*w[3::4,None,None,:]
    taught=merge(withdraw,messages[1],paths[2][2])
    return np.stack([pred[1],pred[2],pred[3],pred[0],f,taught,withdraw,np.array(probe),0*f],1),paths,slow,prior,read
