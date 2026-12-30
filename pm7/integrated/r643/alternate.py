from pm7.integrated.r642.relay import Array,np,sufficient,solve
class Sensor(Array):
    def advance(self,x=None,y=None,current=None):
        z=None
        if x is not None:
            mask=self.links.routing()[0]
            z=solve(mask.astype(float)@sufficient(x,y))
            self.links.update(x,y)
            for j,h in enumerate([1,8]):
                if len(self.hist)<h or self.hist[-h] is None:continue
                prev=self.hist[-h]
                self.stat[j]*=191/192;self.mass[j]=self.mass[j]*191/192+1
                self.stat[j]+=prev[:,:,None]*np.column_stack([prev,z])[:,None,:]
                self.F[j]=np.linalg.solve(self.stat[j,:,:,:4]+.002*self.mass[j]*np.eye(4),self.stat[j,:,:,4:])
        self.p=((self.p if current is None else current)[:,None]@self.F[0])[:,0]
        self.hist=(self.hist+[z])[-8:]
        return z

class Pair:
    def __init__(self):
        self.G=np.zeros((2,128,128));self.H=self.G.copy();self.mass=0;self.count=0;self.W=None
    def add(self,pred,old,z):
        v=np.stack([pred,old]).reshape(2,128)
        self.G*=191/192;self.H*=191/192
        self.G+=v[:,:,None]*v[:,None,:];self.H+=v[:,:,None]*z.ravel()
        self.mass=self.mass*(191/192)+1;self.count+=1;self.W=None
    def apply(self,now,fresh,previous):
        if self.W is None:self.W=np.linalg.solve(self.G+.002*max(self.mass,1)*np.eye(128),self.H)
        a,b=self.W
        return [(v.ravel()@w).reshape(32,4) for v,w in ((now,a),(now,b),(fresh,a),(previous,b))]

