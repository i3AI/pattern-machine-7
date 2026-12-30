from pm7.integrated.r809.unit import *
class Online:
    def __init__(self,b,k):
        self.b=b
        self.units=[Unit(1,np.random.default_rng([810,k,2,j])) for j in range(2)]
        self.buf=[]
        self.A=np.zeros((6,4,4));self.D=self.A.copy()
        self.h=np.zeros(6)
    def add(self,v,s,w,privileged):
        sparse=np.zeros(4);sparse[s]=4*w
        self.buf.append([v,sparse,privileged])
        if len(self.buf)<8:return
        block=np.stack(self.buf).transpose(1,0,2).reshape(3,1,2,1,4,4);self.buf=[]
        for j,u in enumerate(self.units):
            u.observe(block[0],block[j+1])
            if u.stats[0].count%8:continue
            a,b,C,_=u.stats[0].centered()
            for i in ([0,1,2,3,4] if j==0 else [5]):
                d=np.linalg.eigh(C+C.T)[1][:,-1] if i==3 else u.basis(0)[0]
                if self.D[i].ravel()@d<0:d=-d
                self.A[i]=((a+b)/2).reshape(4,4)
                self.D[i]=d.reshape(4,4)
    def decode(self,v):
        b=self.b
        self.a=(b.mean[1]+((v@self.A)*b.std[1])[:,:,None]*b.basis[1]).reshape(6,4,4,4)
        self.d=(((v@self.D)*b.std[1])[:,:,None]*b.basis[1]).reshape(6,4,4,4)
    def revise(self,j,x,y,mask):
        a=x@self.a[:,j];d=x@self.d[np.arange(6),[j,j,j,j,(j+1)%4,j]]
        self.h+=mask*(d*(y-a-self.h[:,None,None]*d)).sum((1,2))/(1+(d*d).sum((1,2)))
    def choose(self,v,s,x,y,t,q):
        self.decode(v);self.h*=np.array([.9,0,0,.9,.9,.9])
        self.revise(s,x,y,np.array([1,1,0,1,1,1]))
        return q@(self.a[:,t]+self.h[:,None,None]*self.d[:,t])
    def observe(self,t,x,y):
        self.revise(t,x,y,np.array([1,0,0,1,1,1]))
