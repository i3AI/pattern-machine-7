import numpy as np
from ..r462.recall import Recall

class Forward(Recall):
    """A map object identifies one immutable stored version. Keep only live versions."""
    def __init__(self,seed):
        super().__init__(seed)
        self.losses={}
        self.live={}
        self.clock=0
        self.serial=0

    def predict_all(self):
        p,retro,_,_=self.predict()
        self.pending_forecasts={}
        current={}
        def evaluate(ws,store):
            keys=[];pred=[];loss=[]
            for pos,w in enumerate(ws):
                if pos==0:key=0
                elif pos==len(ws)-1:key=-1
                elif (store,id(w)) in current:key=current[(store,id(w))][0]
                elif (store,id(w)) in self.live:key=self.live[(store,id(w))][0]
                else:
                    self.serial+=1;key=self.serial
                if key>0:current[(store,id(w))]=(key,w)
                keys.append(key)
                value=self.hist[-1]@w if self.hist else np.zeros(8)
                pred.append(value)
                self.pending_forecasts[key]=value
                past=self.losses.get(key,[])
                loss.append(sum(past) if len(past)==2 or key==0 else np.inf)
            return np.array(keys),np.stack(pred),np.array(loss)
        # Give the evolving rolling predictor its own identity even before the first fit.
        if self.recent is self.zero:self.recent=self.zero.copy()
        a,x,l=evaluate([self.zero,*self.stored(),self.recent],0)
        b,y,m=evaluate([self.zero,*self.snap,self.recent],1)
        self.live=current
        i=l.argmin();j=m.argmin()
        return np.stack([x[i],p[0],y[j],p[2],p[3],p[5],-x[i],x[l[:-1].argmin()]]),dict(
            bank=a,snap=b,rb=retro,choice=a[i],sample=b[j],x=x,y=y)

    def learn(self,z):
        self.losses={k:(self.losses.get(k,[])+[float(np.sum((v-z)**2))])[-2:] for k,v in self.pending_forecasts.items()}
        self.clock+=1
        return self.observe(z)
