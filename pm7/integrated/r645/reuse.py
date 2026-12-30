from pm7.integrated.r644.ground import *
class Reuse(Machine):
    def __init__(self,refs):
        super().__init__(refs)
        self.translate=[[Map(),Map()] for _ in range(2)]
        self.recent=np.zeros((2,2,32,4,8));self.mass=np.zeros((2,2))
        self.F=np.zeros((2,2,32,4,4));self.pending=None
    def states(self,a,x,J,y,v):
        p=v[1].reshape(32,4)
        if self.hist and self.hist[-1][0]==a:
            p=(self.hist[-1][1].reshape(32,1,4)@self.F[a,0])[:,0]
        S=self.ties[a].routing()[0][:,J].astype(float)@sufficient(x[J],y)
        current=.9*posterior(S,p,.0025)[0]+.1*v[2].reshape(32,4)
        now=np.stack([current,v[2].reshape(32,4)])
        ahead=(now[None,:,:,None,:]@self.F[a,:,None])[:,:,:,0]
        return np.concatenate([now[None],ahead])
    def transfer(self,a,states,aligned,standard,Q):
        d=1-a;T,L=self.translate[d]
        v=states.reshape(3,2,128)
        sent=v[:,0]@T.W
        old=np.stack([sent[0],sent[0]@self.maps[d,d,1].W,sent[0]@self.maps[d,d,8].W])
        z=np.stack([sent,standard[:,0],old,v[:,0]@L.W,aligned.reshape(3,128),v[:,1]@T.W,np.zeros_like(sent)],1)
        mask,i,ok=self.ties[d].routing()
        return (z.reshape(3,7,32,4)[:,:,i]*Q[:,None]).sum(3)*ok,sent
    def learn(self,a,x,y):
        old=self.hist.copy()
        z=super().learn(a,x,y)
        if old and old[-1][0]!=a:
            self.translate[a][0].add(self.pending,z)
            self.translate[a][1].add(old[-1][1],z)
        self.pending=z@self.maps[a,a,1].W
        for i,h in enumerate([1,8]):
            if len(old)<h or old[-h][0]!=a:continue
            v=old[-h][1].reshape(32,4)
            S=self.recent[a,i];S*=63/64;self.mass[a,i]=self.mass[a,i]*63/64+1
            S+=v[:,:,None]*np.column_stack([v,z.reshape(32,4)])[:,None,:]
            self.F[a,i]=np.linalg.solve(S[:,:,:4]+.002*self.mass[a,i]*np.eye(4),S[:,:,4:])
        return z
