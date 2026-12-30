import numpy as np
class Net:
    def __init__(self,k):
        rng=np.random.default_rng([696,k,1])
        self.live=rng.normal(0,.15,(4,8))
        self.adapt=self.live.copy()
        self.oracle=np.repeat(self.live[None],3,0)
        self.slots=np.zeros((3,2,4,8))
        self.used=np.zeros((3,2,4),int)
        self.buffer=np.zeros((3,4,32),int)
        self.n=0
    def update(self,a,i,j,t):
        rows=np.arange(4)[:,None];x=a[rows,i];y=a[rows,j]
        error=.04*(t-x*y);g=np.zeros_like(a)
        np.add.at(g,(rows,i),error*y);np.add.at(g,(rows,j),error*x)
        a+=g;np.clip(a,-1,1,out=a)
    def check(self,i,j,y,wire,train):
        pos=(self.n%8)*4
        self.buffer[:,:,pos:pos+4]=np.stack([i,j,y])
        self.n+=1
        self.update(self.adapt,i,j,y)
        if train:
            self.update(self.live,i,j,y)
            a=self.oracle[wire,np.arange(4)]
            self.update(a,i,j,y)
            self.oracle[wire,np.arange(4)]=a
    def choose(self,wire,train):
        sites=np.arange(4)
        choice=np.full((3,4),2)
        if self.n:
            i,j,t=self.buffer[:,:,:min(32,self.n*4)]
            pool=np.concatenate([self.slots.reshape(6,4,8),self.live[None]])
            loss=((pool[:,sites[:,None],i]*pool[:,sites[:,None],j]-t)**2).mean(2)
            prev=loss[:6].reshape(3,2,4);prev[self.used==0]=np.inf
            cost=np.concatenate([prev,np.broadcast_to(loss[-1],(3,1,4))],1)
            cost[2]=cost[2].mean(1,keepdims=True)
            choice=cost.argmin(1)
            if train:
                self.used+=choice[:,None]==np.arange(2)[None,:,None]
                save=(cost[:,2]<.85)&(cost[:,2]+.10<cost[:,:2].min(1))
                save[1]=self.n%96==0
                target=self.used.argmin(1);target[1]=(self.n//96-1)%2
                for method,site in zip(*np.where(save)):
                    ix=target[method,site]
                    self.slots[method,ix,site]=self.live[site]
                    self.used[method,ix,site]=1
        pool=np.concatenate([self.slots,np.broadcast_to(self.live,(3,1,4,8))],1)
        a,b,c=pool[np.arange(3)[:,None],choice,sites]
        shift=np.roll(choice[0],-1)
        shift=np.where(self.used[0,np.minimum(1,shift),sites]==0,2,shift)
        return np.stack([a,self.live,b,c,pool[0,shift,sites],self.oracle[wire,sites],self.adapt]),choice
