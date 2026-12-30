import numpy as np
from pm7.integrated.r589.stack import unit,emit,fit,lift,project
from pm7.integrated.r594.teach import patches
zones=np.arange(196)//98*2+(np.arange(196)%14>=7)
def desc(f):
    a,b=f[:,0],f[:,1]
    return np.stack([abs(w).mean((-1,-2)) for w in (b-.5,b-a,np.diff(b,axis=-1),np.diff(b,axis=-2))],-1)
def encode(f):
    x=patches(4*(f[:,:2]-.5)).reshape(-1,2,196,12).transpose(0,2,1,3)
    local=desc(f[:,:2].reshape(-1,2,2,14,2,14).transpose(0,1,2,4,3,5).reshape(-1,2,4,14,14))
    return x,local,desc(f[:,:2])
class Recall:
    def __init__(self,f,last,y,ids,label,R):
        x,l,g=encode(f);m=np.arange(len(f))[:,None],ids
        self.a=x[m].reshape(-1,2,12)[-4096:]
        self.b=(4*(y[m]-last[m])).reshape(-1,4)[-4096:]
        self.l=l[m[0],zones[ids]].reshape(-1,4)[-4096:]
        self.g=g.repeat(8,0)[-4096:];self.d=label.repeat(8)[-4096:]
        self.R=R;self.cache={}
    def model(self,ids):
        key=ids.tobytes()
        if key not in self.cache:
            a,b=self.a[ids],self.b[ids]
            p,w=unit(a,b,self.R)
            if len(ids)>512:w=fit(lift(project(a,p)),b)
            self.cache[key]=(p,w)
        return self.cache[key]
    def query(self,f,last,label):
        x,l,g=encode(f);out=np.tile(last[:,None],(1,8,1,1));audit=[]
        allids=np.arange(len(self.d))
        def near(delta):
            order=np.argsort(np.sum(delta[::-1]**2,axis=1),kind='stable')[:512]
            return np.sort(len(self.d)-1-order)
        for i in range(len(f)):
            for j in range(4):
                mask=zones==j;d=label[i,mask][0];v=self.l-l[i,j]
                sets=[near(v),near(self.g-g[i]),near(v[:,:1]),near(v[:,1:2]),allids,allids[-512:],allids[self.d==d][-512:]]
                audit.append([np.mean(self.d[s]==d) for s in sets])
                for h,s in enumerate(sets):
                    out[i,h,mask]+=emit(x[i,mask],self.model(s))[0]/4
        return out.clip(0,1),np.array(audit).reshape(-1,4,7)
