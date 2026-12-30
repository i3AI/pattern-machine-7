import numpy as np
class Field:
    def __init__(self,d=144):
        self.n=0;self.sum=np.zeros(d);self.xx=np.zeros((d,d))
    def add(self,X):
        self.n+=len(X);self.sum+=X.sum(0);self.xx+=X.T@X
    def fit(self):
        self.mean=self.sum/self.n
        self.C=self.xx/self.n-np.outer(self.mean,self.mean)
    def scale(self,P):
        return P/np.sqrt(.01+np.diag(P.T@self.C@P))
    def compress(self,P,width,k,mode):
        C=P.T@self.C@P;blocks=[]
        for i in range(0,len(C),width):
            A=C[i:i+width,i:i+width]
            val,V=np.linalg.eigh(A)
            if mode=='PCA':W=V[:,-k:]
            else:
                U=V/np.sqrt(val+.01)
                B=U.T@np.delete(C[i:i+width],np.s_[i:i+width],1)
                W=U@np.linalg.eigh(B@B.T)[1][:,-k:]
            blocks.append(self.scale(P[:,i:i+width]@W))
        return np.column_stack(blocks)
    def read(self,P,idx):
        assert not P[idx].any()
        C=self.C@P
        return P@np.linalg.solve(P.T@C+.01*np.eye(P.shape[1]),C[idx].T) if P.shape[1] else np.zeros((144,len(idx)))
    def models(self,perm,random):
        I=np.eye(144);F=self.compress(I,9,3,'Predict')
        G=self.compress(I,9,3,'PCA')
        H=self.compress(I[:,perm],9,3,'Predict')
        U=self.compress(F,12,4,'Predict')
        return F,G,U,self.compress(G,12,4,'PCA'),self.compress(H,12,4,'Predict'),self.compress(I,36,4,'Predict'),self.scale(I),self.scale(random)
    def query(self,M,j,large):
        F,G,U,V,W,B,I,R=M
        bank=j if large else j//4
        local=[a for a in range(bank*12,bank*12+12) if a//3!=j] if not large else []
        remote=[a for a in range(16) if a//4!=bank]
        idx=j*(36 if large else 9)+np.arange(36 if large else 9)
        visible=np.delete(np.arange(144),idx)
        P=[np.c_[F[:,local],U[:,remote]],np.c_[G[:,local],V[:,remote]],
           W[:,remote] if large else self.scale(np.delete(np.eye(144),idx,1)@R[visible,:21]),
           F[:,local],np.c_[F[:,local],B[:,remote]],I[:,visible]]
        return np.stack([self.read(p,idx) for p in P]),idx
