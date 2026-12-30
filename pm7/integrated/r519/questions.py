import numpy as np
from pm7.integrated.r517.relations import steps
from pm7.integrated.r516.trust import combine,read
def lag(y,h):
    return np.vstack([np.zeros((h,8)),y[:-h]])
def predict(y):
    x=lag(y,1);t=np.arange(32,len(y),8)
    bank=np.stack([np.stack([v[0] for _,v,_,_ in steps(lag(y,h),y)]) for h in (1,8)],1)
    H=np.concatenate([np.broadcast_to(np.eye(8),(len(t),1,8,8)),bank],1)
    pred=[]
    for l in [8,32]:
        ids=t[:,None]+np.arange(-l,0);X=x[ids][:,None];Y=y[ids][:,None]
        a=H@X.swapaxes(-1,-2)
        w=np.linalg.solve(a@X+.25*np.eye(8),a@Y)
        pred.append(np.concatenate([np.zeros((32,3,8)),np.einsum('ti,tmij->tmj',x[32:],w.repeat(8,axis=0))]))
    weights=[];features=[]
    def mix(a,b):
        z,g,c=combine(y,a,b,[0]);w=read(z,g,c)
        weights.append(w);features.append(z)
        return a+(b-a)*w[:,None]
    l,g,h=[mix(pred[0][:,j],pred[1][:,j]) for j in range(3)]
    i=mix(l,g);j=mix(l,h);m=mix(i,j)
    return np.stack([m,l,i,j,(i+j)/2,x,g,h],1),np.stack(weights,1),np.stack(features,1),np.stack(pred,1),bank
