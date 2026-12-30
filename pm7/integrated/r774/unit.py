import numpy as np
def tr(a):return a.swapaxes(-1,-2)
def outer(v):return v[:,:,None]*v[:,None,:]
def lead(G):return np.linalg.eigh((G+tr(G))*.5)[1][:,:,-1]
class Unit:
    def __init__(self,n):self.m=np.zeros((5,n,8,8))
    def learn(self,X,Y):
        for a,u,v in zip(self.m,[X,X,Y,np.roll(X,1,0),np.roll(X,1,0)],[X,Y,Y,X,Y]):
            a*=.9;a+=tr(u)@v
    def fit(self):
        G,F,H,L,K=self.m;Q=G+.5*np.eye(8)
        B=np.linalg.solve(Q,F);R=K-L@B
        U,_,V=np.linalg.svd(R)
        send=np.roll(U[:,:,0],-1,0);receive=V[:,0,:]
        shared=lead(outer(send)+outer(receive))
        surprise=lead(H-tr(F)@B-tr(B)@F+tr(B)@G@B)
        C=[];dirs=[]
        for s,t in [(send,receive),(shared,shared),(surprise,surprise),(lead(G),lead(G))]:
            a=np.roll(s,1,0)
            gain=np.einsum('ni,nij,nj->n',a,R,t)/np.einsum('ni,nij,nj->n',a,np.roll(Q,1,0),a)
            C.append(a[:,:,None]*t[:,None,:]*gain[:,None,None]);dirs.append(np.stack([s,t],1))
        return B,np.stack(C+[B*0,np.linalg.solve(np.roll(Q,1,0),R)]),np.stack(dirs)
