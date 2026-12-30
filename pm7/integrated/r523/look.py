import numpy as np
from pm7.integrated.r522.anticipate import run_net
def policy(X,loss,order,reserve):
    n=len(loss);m=7
    A=np.zeros((n,7),int);scores=np.zeros((n,4,8));inv=np.eye(m);w=np.zeros(m);past=np.zeros(8)
    for t in range(n):
        s=X[t]@w;scores[t,0]=s
        j=order[t,0] if reserve[t] else order[t,np.argmax(s[order[t]])]
        A[t,0]=j
        v=X[t,j];u=inv@v;u/=1+v@u
        w+=u*(loss[t,j]-s[j]);inv-=np.outer(u,v@inv)
    inv=np.eye(m);w=np.zeros(m)
    for t in range(n):
        x=X[t].copy();x[:,4:]=0
        s=x@w;scores[t,1]=s
        j=order[t,0] if reserve[t] else order[t,np.argmax(s[order[t]])]
        A[t,1]=j
        v=x[j];u=inv@v;u/=1+v@u
        w+=u*(loss[t,j]-s[j]);inv-=np.outer(u,v@inv)
        scores[t,2]=past
        j=order[t,0] if reserve[t] else order[t,np.argmax(past[order[t]])]
        A[t,5]=j;past[j]+=.125*(loss[t,j]-past[j])
    for j,k in enumerate([3,5,6],2):
        v=X[:,:,k];a=np.take_along_axis(v,order,1)
        A[:,j]=order[np.arange(n),np.where(reserve,0,a.argmax(1))]
    A[:,6]=order[:,0]
    return A,scores[:,:3]
def look(obs,clean,k):
    n=len(clean)
    p,links,c,raw,h,sub,w,z=run_net(obs[:-1],obs[1:])
    f=p[:,4];b=p[:,1];a=obs[1:]
    X=np.stack([np.ones_like(a),a*a,f*f,(a-f)**2,b*b,(a-b)**2,(f-b)**2],2)
    loss=(clean-a)**2
    r=np.random.default_rng([523,k,2])
    order=r.random((n,8)).argsort(1);reserve=r.random(n)<.1
    A,scores=policy(X,loss,order,reserve)
    A=np.column_stack([A,loss.argmax(1),np.full(n,-1)])
    taken=np.column_stack([np.take_along_axis(loss,A[:,:8],axis=1),np.zeros(n)])
    cost=(loss.sum(1,keepdims=True)-taken)/8
    return cost,A,scores,X,order,reserve,(f,b,c,h[:,1],sub[:,1],w[:,1],z[:,1],links)
