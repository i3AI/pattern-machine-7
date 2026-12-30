import numpy as np
from pm7.integrated.r639.anchors import Ties,random_ties,sufficient,solve

def message(mask,v):
    S=mask.astype(float)@v
    return solve(S),S[:,16:20]/S[:,20,None]

class Dynamics:
    def __init__(self,n,refs,rank,group):
        self.ties=Ties(n,refs);self.rank=rank
        self.group=group;self.true=np.eye(4)[group].T
        self.hist=[];self.stat=np.zeros((2,len(refs)*3+n+4,4,8))
        self.mass=np.zeros(2)
    def issue(self,x,y,query):
        mask,index,ok=self.ties.routing()
        rm,ri,ro=random_ties(self.rank,mask.sum(1))
        v=sufficient(x,y)
        z,mean=message(mask,v);rnd=message(rm,v)[0];true=message(self.true,v)[0]
        r=len(z);n=len(x)
        now=np.vstack([z,mean,rnd,x*y[:,None],true])
        where=np.stack([index,r+index,2*r+ri,3*r+np.arange(n),3*r+n+self.group])
        valid=np.stack([ok,ok,ro,np.ones(n,bool),np.ones(n,bool)])
        out=[];upper=[]
        for h,lag in enumerate([1,8]):
            if len(self.hist)>=lag:
                prev=self.hist[-lag]
                self.stat[h]*=191/192;self.mass[h]=self.mass[h]*191/192+1
                self.stat[h]+=prev[:,:,None]*np.column_stack([prev,now])[:,None,:]
            G=self.stat[h,:,:,:4]+.002*max(self.mass[h],1)*np.eye(4)
            W=np.linalg.solve(G,self.stat[h,:,:,4:])
            future=(now[:,None,:]@W)[:,0]
            upper.append(future[:r])
            pred=(future[where]*query[h]).sum(2)*valid
            out.append(np.vstack([pred,(z[index]*query[h]).sum(1)*ok,np.zeros(n)]))
        self.hist=(self.hist+[now])[-8:]
        self.ties.update(x,y)
        return np.stack(out),z,np.stack(upper),index,ok,mask
