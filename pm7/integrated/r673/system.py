import numpy as np
from pm7.integrated.r669.system import new
class Fusion:
    def __init__(self):
        self.heads=[new(7,6),new(7,6)]
        self.history=[];self.forecasts=[]
        self.err=np.zeros((2,2));self.fit=np.zeros((2,2))
    def predict(self,z,full,mask):
        a=full.copy()
        a[~mask,:6]=(z.reshape(4,64,-1)[~mask,:2]**2).mean(1)
        b=np.vstack([self.history[-1] if self.history else np.r_[np.zeros(6),1],full[:3]])
        self.history=[full[-1].copy()]
        x=a@self.heads[0].w;p=b@self.heads[1].w
        old=np.array((self.forecasts+[row.copy() for row in p])[-4:]) if len(self.forecasts)<4 else np.array(self.forecasts[-4:])
        self.forecasts=(self.forecasts+list(p.copy()))[-4:]
        return a,b,x,p,old
    def learn(self,v,y,mask,t,D):
        a,b,x,p,_=v
        if t>=448:
            for i in [0,1]:
                ix=mask==i;self.err[i]+=[np.mean((h[ix]-y[ix])**2) for h in (x,p)]
                g=x[ix]-p[ix];self.fit[i]+=[np.sum((D[ix]-p[ix])*g),np.sum(g*g)]
        for l,f,r in zip(self.heads,[a,b],[x,p]):l.update(f,np.sign(y-r))
    def weights(self):
        precision=1/np.maximum(self.err/64,1e-8)
        return precision[:,0]/precision.sum(1),np.clip(self.fit[:,0]/np.maximum(self.fit[:,1],1e-8),0,1)
    def combine(self,v,mask):
        _,_,x,p,old=v;w,h=self.weights()
        def mix(rate,prior):
            r=rate[mask.astype(int),None]
            return r*x+(1-r)*prior
        return np.stack([mix(w,p),x,p,(x+p)/2,mix(w,old),mix(h,p),np.zeros_like(x)],1)
