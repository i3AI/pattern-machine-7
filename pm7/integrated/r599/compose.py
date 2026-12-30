import numpy as np
from pm7.integrated.r589.stack import forecast,unit,emit,fit
def linear(x):return np.c_[np.ones(len(x)),x.reshape(len(x),-1)]
def basis(x):return np.stack([np.ones(x.shape[:-1]),x[...,0],x[...,1],x[...,0]*x[...,1]],-1)
def memories(X,B,Y,L,R,probe):
    t=16384
    H=forecast(X,B,R,t)
    state=np.stack([emit(probe[:,j*2:j*2+2],unit(X[:t-5,j*2:j*2+2],B[:t-5,j],R[j]))[0] for j in (0,1)],1)
    def infer(ids,test,h):
        return np.stack([linear(test)@fit(linear(X[ids]),Y[ids]),emit(h,unit(H[ids],Y[ids],R[2]))[0]])
    routes=[];preds=[]
    for l,u in [(1024,4096),(4096,10240),(10240,t-17)]:
        a=np.arange(l,u)
        v=a[-512:];p=infer(a[:-512],X[v],H[v])
        o=np.mean((p-Y[v])**2,1).argmin(0)
        preds.append(infer(a,probe,state)[o,:,np.arange(2)].T);routes.append(o)
    W=fit(basis(Y[:t-35]),L[:t-35])
    return np.stack(preds,1),np.array(routes),W,state
def compose(p,observed,truth,W):
    risk=np.mean((p[:110]-observed[:,None])**2,0)
    ids=risk.argmin(0);whole=risk.sum(1).argmin()
    x=p[110:];known=x[:,[1,2],[0,1]]
    parts=x[:,ids,[0,1]]
    code=np.stack([parts,x[:,whole],x[:,1]+x[:,2]-x[:,0],x.mean(1),x[:,2],known,truth,truth],1)
    y=basis(code)@W
    bank=basis(x)@W
    y[:,2]=bank[:,1]+bank[:,2]-bank[:,0]
    return y,code,risk,ids,whole
