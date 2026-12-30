from pm7.integrated.r820.unit import *
def classify(X,Y,Q):
    a=X.mean(0);b=Y.mean(0)
    h=X-a;scale=max(np.square(h).sum()/len(X),1e-10)
    return b+(Q-a)@np.linalg.solve(h.T@h+.01*len(X)*scale*np.eye(h.shape[1]),h.T@(Y-b))
def read(agent,X,Y,U):
    z=halves(X,Y).mean(2)
    m=((z[:,None]-agent.a[:,:4])*agent.d[:,:4]).sum(3)/agent.scale[:,:4]
    B=agent.A+(agent.h[0]*agent.D.reshape(-1,4,4))
    v=np.einsum('bni,nij->bnj',m,B)
    k=agent.score[0]/agent.n
    w=np.exp(-(k-k.min((1,2),keepdims=True))/.05)
    w/=w.sum((1,2),keepdims=True)
    F=np.column_stack([X.reshape(len(X),-1),Y.reshape(len(X),-1)])
    out=[]
    for j in range(4):
        H=agent.a[:,4+j]+agent.d[:,4+j]*(v[:,:,j]*agent.scale[:,4+j])[:,:,None]
        slow=U[:,j,None]@H.reshape(len(X),-1,4,4)
        W=agent.W[:,j]
        direct=np.einsum('bi,nij->bnj',F,W[:,:128])[:,:,None]+U[:,j,None]@W[:,128:]
        out.append((w[j,:,0,None,None]*slow+w[j,:,1,None,None]*direct).sum(1))
    return np.stack(out,1).reshape(len(X),64)
def visible(views):
    x,y,u,_,_=views(np.arange(1,197,dtype=float).reshape(1,14,14))
    return np.setdiff1d(np.unique(np.r_[x[0,:,:3,:3].ravel(),x[0,:,3,:3].ravel(),y.ravel(),u[0,:,:,:3].ravel()]),[0]).astype(int)-1
