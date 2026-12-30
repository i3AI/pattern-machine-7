import numpy as np
from pm7.integrated.r713.unit import Net,Fit,features

def reconstruct(history,through,clock,weights,lag):
    last4=clock//4*4
    last16=clock//16*16
    def group(end,size):
        pos=through+end-clock
        a=history[pos-size-lag:pos-lag].copy()
        if end==clock:a[-1]=history[through-1]
        return a.mean(0)
    four=group(last4,4)
    sixteen=group(last16,16)
    upper=np.r_[1.,sixteen]@weights[(last16-1)//34][1]
    return np.r_[1.,four,upper]@weights[(last4-1)//34][0]

class System:
    def __init__(self):
        self.past=np.zeros((1120,8))
        self.w={}
        self.t=0
        self.readers=[[Fit(n,8) for n in (10,17,18)] for _ in range(2)]
    def issue(self,net,h,i,t):
        w=net.unit.up
        self.w[self.t]=(w.slow.w.copy(),w.up.fast.w.copy())
        self.w.pop(self.t-2,None)
        history=np.vstack([self.past,h])
        mean=np.stack([history[j-16:j].mean(0) for j in range(1120,1154)])
        self.past=history[-1120:]
        label=np.full((34,1),2*i-1.)
        extra=[features(h,label),features(h,mean),features(h,label,mean)]
        z,x,p=base=net.issue(h)
        alt=z[:8].copy()
        if t>=64:
            for j in range(8):
                q=34*self.t+j+1
                live=reconstruct(history,1121+j,q,self.w,0)
                assert np.allclose(live,z[j],atol=1e-12,rtol=0)
                alt[j]=reconstruct(history,1121+j,q,self.w,1088)
        self.t+=1
        pred=[];messages=[]
        for m in (1,6):
            u=features(h[:8],alt@net.frames[m])
            pred.extend([p[:8,:,m],np.stack([u@row[m].w for row in net.readers],1)])
            messages.extend([x[m][:8,9:],u[:,9:]])
        pred.append(p[:8,:,7])
        for j,e in enumerate(extra):pred.append(np.stack([e[:8]@row[j].w for row in self.readers],1))
        return np.stack(pred,2),base,extra,messages
    def learn(self,net,h,y,o,v):
        net.learn(h,y,o[1],v)
        for j in range(v+1):
            for f,x in zip(self.readers[j],o[2]):f.update(x[8:27],y[8:,j])
