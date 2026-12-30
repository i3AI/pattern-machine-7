import numpy as np
class Clock:
    def __init__(self,n):
        self.G=np.tile(1.1*np.eye(32),(12,1,1))
        self.H=np.zeros((12,32,8))
        self.total=np.zeros((12,n,8))
        self.count=np.full((12,n,1),1.1)
        self.loss=np.zeros((2,12));self.j=np.arange(12)
    def read(self,Z,i,s,d):
        W=np.linalg.solve(self.G,self.H)
        forecasts=np.stack([(Z[:,None]@W)[:,0],s[:,None]*self.total[self.j,i]/self.count[self.j,i]])
        self.loss+=((forecasts-d)**2).mean(2)
        self.G+=Z[:,:,None]*Z[:,None,:];self.H+=Z[:,:,None]*d
        self.total[self.j,i]+=s[:,None]*d
        self.count[self.j,i]+=1
        return forecasts
def choose(level,goal,history,p,lag,menu):
    base=level*.9**lag
    for u in range(1,lag):
        code=history[-u]
        base+=.9**u*np.sign(code)*p[abs(code)-1]
    a=p[menu];dot=a@(goal-base)
    b=((a*a).sum(1)-2*abs(dot)).argmin()
    return (menu[b]+1)*(1 if dot[b]>=0 else -1),base

