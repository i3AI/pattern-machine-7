import numpy as np
from pm7.integrated.r589.stack import unit,emit,fit
def inputs(x,y,u,noise):
    a=np.zeros((len(u),2,2,12));a[:,:,:,0]=1
    a[:,:,0,1:3]=x;a[:,:,0,3:5]=y;a[:,:,0,5:]=noise;a[:,:,1,1:3]=u
    v=np.empty((len(u),11));v[:,0]=1;v[:,1:5]=x.ravel();v[:,5:7]=y;v[:,7:]=u.reshape(-1,4)
    return a,v
def train(t,A,V,Z,H,Y,R):
    lo=[unit(A[:t,j],Z[:t,j],R[j]) for j in range(2)]
    loc=fit(V[t-512:t],Z[t-512:t,:,:2].reshape(-1,4))
    if t<3072:return lo,loc,None
    sl=slice(1024,t-1)
    hi=[unit(z[sl],Y[sl],R[2],m) for z,m in [(H,'send'),(H,'wide'),(Z,'send')]]
    return lo,loc,(hi,fit(V[t-513:t-1],Y[t-513:t-1]))
def predict(model,a,v,z,x,y,joint):
    lo,loc,high=model
    h=np.stack([emit(a[:,j],lo[j])[0] for j in range(2)],1)
    if joint:
        hi,w=high
        p=[emit(h,hi[0])[0],emit(h,hi[1])[0],v@w,np.tile(y,(len(a),1)),emit(z,hi[2])[0]]
    else:
        l=h[:,:,:2].reshape(len(a),4)
        p=[l,l,v@loc,np.tile(x.ravel(),(len(a),1)),l]
    return np.array(p),h
