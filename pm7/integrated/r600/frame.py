import numpy as np
from pm7.integrated.r599.compose import linear,fit,forecast,unit,emit
def quad(x):
    a,b=x[...,0],x[...,1]
    return np.stack([np.ones_like(a),a,b,a*b,a*a,b*b],-1)
def contrast(pred,y):
    diff=pred[:,1:]-pred[:,:1]
    A=diff[:110].transpose(0,2,1).reshape(-1,2)
    w=fit(A,(y-pred[:110,0]).ravel()).clip(-1,1)
    return pred[110:,0]+np.einsum('bij,i->bj',diff[110:],w),w
def models(X,B,Y,L,R,probe,Q):
    F=linear(X);test=linear(probe)
    H=forecast(X,B,R,16384)
    state=np.stack([emit(probe[:,j*2:j*2+2],unit(X[:16379,j*2:j*2+2],B[:16379,j],R[j]))[0] for j in (0,1)],1)
    weights=[];archive=[]
    for l,u in [(1024,4096),(4096,10240),(10240,16367)]:
        a=np.arange(l,u)
        def infer(i,x,h):
            W=fit(F[i],Y[i])
            p=emit(h,unit(H[i],Y[i],R[2]))[0]
            return np.stack([x@W,p]),W
        v=a[-512:]
        valid,_=infer(a[:-512],F[v],H[v]);out,W=infer(a,test,state)
        weights.append(W[1:]);archive.append((valid-Y[v],out))
    frames=[];ratio=[]
    for i,j in [(0,1),(0,2),(1,2)]:
        _,s,V=np.linalg.svd(weights[i]-weights[j],full_matrices=False)
        frames.append(V.T);ratio.append(s[1]/s[0])
    P=frames[np.argmin(ratio)]
    y=Y[16384:16494]
    def bank(U):
        paths=[];pred=[]
        for err,p in archive:
            pick=np.mean((err@U)**2,1).argmin(0)
            paths.append(pick);pred.append((p@U)[pick,:,np.arange(2)].T)
        v=np.stack(pred,1)
        risk=np.mean((v[:110]-(y@U)[:,None])**2,0)
        ids=risk.argmin(0)
        return v[110:,ids,np.arange(2)]@U.T,v@U.T,dict(ids=ids,risk=risk,paths=paths)
    learn,a,m=bank(P);axes,b,n=bank(np.eye(2));aligned,c,h=bank(Q.T)
    whole=int(m['risk'].sum(1).argmin())
    raw,w=contrast(b,y);both,w2=contrast(a,y)
    W=fit(quad(Y[:16349]),L[:16349])
    return np.stack([learn,axes,a[110:,whole],raw,both,aligned],1),W,state,np.stack([a,b,c],1),dict(frame=P,ratio=ratio,whole=whole,weights=[w,w2],routes=[m,n,h])
