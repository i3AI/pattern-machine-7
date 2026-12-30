import numpy as np
from pm7.integrated.r546.unit import Unit

def pool(x):
    return x.reshape(-1,8,2).mean(-1)
class Link:
    def __init__(self):
        self.sender=Unit(np.zeros((1,32,16)))
        self.reader=[Unit(np.zeros((1,8,16))) for _ in range(3)]
        self.pending={}
        self.history={}
    def step(self,t,h,x,valid,source,target):
        if t in self.pending:
            ok,late,s,r=self.pending.pop(t)
            if ok and source is not None:self.sender.observe(s,source[None,None])
            if target is not None:
                for i,v in enumerate([ok,ok,late]):
                    if v:self.reader[i].observe(r[i],target[None,None])
        s=self.sender.issue(x.reshape(1,1,32),np.zeros((1,1,16)))
        msg=pool(s[2])[0]
        lag,late=self.history.pop(t,(np.zeros(8),False))
        self.history[t+7]=(msg,valid)
        z=np.stack([msg,pool(x[-1])[0],lag])[:,None]
        r=[u.issue(z[i:i+1],np.zeros((1,1,16))) for i,u in enumerate(self.reader)]
        self.pending[t+h]=(valid,late,s,r)
        return s[2][0,0],z[:,0],np.stack([ticket[2][0,0] for ticket in r])
def network(y,mask):
    links=[[Link(),Link()] for _ in range(2)]
    last=np.zeros((2,16))
    for t,frame in enumerate(y):
        current=np.where(mask[t,:,None],frame,last)
        x=np.stack([last,current],1)
        if t==256:
            frozen=[[(l.sender.w[0].copy(),l.reader[0].w[0].copy()) for l in row] for row in links]
        outs=[]
        for j,row in enumerate(links):
            src=current[j] if mask[t,j] else None
            dst=current[1-j] if mask[t,1-j] else None
            ok=t>0 and mask[t,j] and mask[t-1,j]
            parts=[]
            for i,h in enumerate((1,3)):
                s,z,r=row[i].step(t,h,x[j],ok,src,dst)
                if t>=256:
                    a,b=frozen[j][i]
                    f=x[j].flatten()@a
                    parts.append((s,z,r,f,pool(f)[0]@b))
            outs.append(parts)
        last=current
        if t>=256:yield t,x,outs

