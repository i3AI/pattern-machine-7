import numpy as np
from pm7.integrated.r579.views import fit
def lift(u):
    x,y=u[:,0],u[:,1]
    return np.c_[x,y,(x[:,:,None]*y[:,None,:]).reshape(len(x),-1)]
def top(A):return np.linalg.eigh(A)[1][:,-4:]
def train(h,p,y,given,modes):
    out={}
    if any(i<3 for i in modes):
        wide=fit(lift(h[p]),y)
        w=wide[24:].reshape(12,12,4)
    for i in modes:
        if i==1:
            out[i]=(np.array([np.eye(12)]*2),wide);continue
        proj=[]
        for j in range(2):
            if i in (0,2):
                M=wide[j*12:j*12+12];S=M@M.T
                if i==0:
                    B=np.moveaxis(w,j,0).reshape(12,-1)
                    S+=B@B.T
                P=top(S)
            elif i==3:
                A=np.split(h,2)[j];A=A-A.mean(0)
                P=top(A.T@A)
            elif i==4:P=np.eye(12)[:,:4]
            else:P=given[j]
            proj.append(P)
        P=np.array(proj)
        out[i]=P,fit(lift(project(h[p],P)),y)
    return out
def project(a,P):return np.einsum('bjd,jdf->bjf',a,P)
def predict(h,p,model):
    P,W=model
    z=project(h[p],P)
    return lift(z)@W,z
