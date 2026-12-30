from pm7.integrated.r810.unit import *

def allocate(scores):
    flat=scores.ravel()
    keep=np.zeros_like(flat,dtype=bool)
    top=np.argsort(-flat,kind='stable')[:8]
    keep[top]=flat[top]>0
    return keep.reshape(scores.shape)

def fit(v,w,s):
    # Same two halves and inverse sampling probability as Online.add.
    sparse=4*w[:,:,None]*(s[:,:,None]==np.arange(4))
    z=np.einsum('tbi,tbj->tbij',v,sparse).reshape(-1,2,4,4,16).mean(2)
    train=z[:512];mu=train.mean((0,1))
    X,Y=(train-train.mean(0)).transpose(1,2,0,3)
    C=X.transpose(0,2,1)@Y
    D=np.linalg.eigh(C+C.transpose(0,2,1))[1].transpose(0,2,1)[:,::-1]
    a,b=(z[512:]-mu).transpose(1,2,0,3)
    score=((a@D.transpose(0,2,1))*(b@D.transpose(0,2,1))).mean(1)
    selected=allocate(score);direct=allocate((a*b).mean(1))
    ranks=np.arange(16)
    directions=np.stack([D*selected[:,:,None],D*(ranks<2)[None,:,None],D*(ranks<1)[None,:,None],
                         D,direct[:,:,None]*np.eye(16),D*0],1)
    return mu.reshape(4,4,4),directions.reshape(4,6,16,4,4),score

class Population:
    def __init__(self,b,A,D):
        self.b=b;self.A=A;self.D=D;self.h=np.zeros(D.shape[:3])
    def row(self,j,x):
        i=np.arange(4)
        M=self.b.mean[1,j].reshape(4,4,4)
        L=self.b.basis[1,j].reshape(4,4,4)*self.b.std[1,j,None,None]
        return x@M,x@L,self.a[i,j],self.d[i,:,:,j]
    def update(self,j,x,y):
        M,L,a,d=self.row(j,x)
        r=((y-M)*L).sum((1,2));norm=(L*L).sum((1,2))
        err=r[:,None]-norm[:,None]*(a[:,None]+(self.h*d).sum(2))
        self.h+=d*(err/(1+norm[:,None]*(d*d).sum(2)))[:,:,None]
    def choose(self,v,s,x,y,t,q):
        self.h*=.9
        self.a=np.einsum('bi,bij->bj',v,self.A)
        self.d=np.einsum('bi,bmrij->bmrj',v,self.D)
        self.update(s,x,y)
        M,L,a,d=self.row(t,q)
        return M[:,None]+L[:,None]*(a[:,None]+(self.h*d).sum(2))[:,:,None,None]
    def observe(self,t,q,T,pick):
        # Caller supplies just the outcome of each model's own choice.
        M,L,a,d=self.row(t,q)
        i=np.arange(4)[:,None]
        L=L[i,pick];M=M[i,pick]
        r=((T-M)*L).sum(2);norm=(L*L).sum(2)
        self.h+=d*((r-norm*(a[:,None]+(self.h*d).sum(2)))/(1+norm*(d*d).sum(2)))[:,:,None]
