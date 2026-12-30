from pm7.integrated.r636.link import Link,Upper,base,normalize,np,C,E
class Adaptive:
    def __init__(self):
        self.maps=np.zeros((6,8,12));self.n=0;self.last=0
    def add(self,c,i):
        if self.n==0:self.n=1
        w=self.maps[self.last,c]
        if w.sum() and w.argmax()!=i:
            a=self.maps[:self.n,c];tot=a.sum(1)
            support=a[:,i]/np.maximum(1,tot)
            if support.max()>0:self.last=int(support.argmax())
            elif self.n<6:self.last=self.n;self.n+=1
            else:self.last=int(tot.argmin())
        self.maps[self.last,c,i]+=1
class Teach:
    def __init__(self):
        self.u=Link();self.ad=Adaptive();self.other=Upper()
        self.pool=np.zeros((8,12));self.told=np.zeros((4,8,12))
    def update(self,c,d,r,a,b):
        u=self.u;i,j=u.update(c,d,a,b)
        if a is None:
            if u.pairs[:,j].sum()==0:return i,j
            i=int(u.pairs[:,j].argmax());self.other.add(c,i)
        self.ad.add(c,i);self.pool[c,i]+=1;self.told[r,c,i]+=1
        return i,j
    def issue(self,r):
        u=self.u
        M=np.concatenate([v.bank.W[:v.bank.size] for v in (u.A,self.other)])
        c,l=np.array(u.A.hist).T
        best=((M[:,c]-E[l])**2).sum((1,2)).argmin()
        b=base(u.a)
        def mix(x):return .85*normalize(x,b)+.15*b
        return np.stack([mix(self.ad.maps[self.ad.last]),u.branches[0].prior(u.a),u.A.prior(u.a),
                         mix(M[best]),u.branches[2].prior(u.a),mix(self.pool),mix(self.told[r])])
