from pm7.integrated.r814.unit import *
class Pair:
    def __init__(self,X,Y):
        self.field=Field(96)
        for row in np.column_stack([X,Y]):self.field.add(row[None])
        self.field.fit()
        self.a,self.b=self.field.mean.reshape(2,48)
        C=self.field.C
        self.xx=C[:48,:48];self.xy=C[:48,48:];self.yy=C[48:,48:]
    def raw(self,X):
        return self.b+(X-self.a)@np.linalg.solve(self.xx+.01*np.eye(48),self.xy)
def chain(L,R,X):
    C=(L.yy+R.xx)/2+np.outer(L.b-R.a,L.b-R.a)/4
    val,V=np.linalg.eigh(C);W=V/np.sqrt(val+.01)
    T=W.T@(L.xy.T@L.xy+R.xy@R.xy.T)@W
    U=W@np.linalg.eigh(T)[1][:,-8:]
    B=L.raw(X)-R.a
    def infer(P,shift=False):
        h=B@P
        if shift:h=np.roll(h,1,axis=1)
        return R.b+h@np.linalg.solve(P.T@R.xx@P+.01*np.eye(P.shape[1]),P.T@R.xy)
    return [infer(U),infer(W[:,-8:]),infer(W),infer(U,True)]
def loss(P,T,mu):
    scores=np.einsum('gimd,gjmd->gimj',(P-mu).reshape(128,8,-1,48),(T[:,None]-mu).reshape(128,8,-1,48))
    err=scores.argmax(3)!=np.arange(8)[None,:,None]
    return err.reshape(len(T),-1).astype(float),((P-T[:,None])**2).mean(2)
