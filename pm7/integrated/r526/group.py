import numpy as np
from pm7.integrated.r524.spatial import patches,window

directions=np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1)])
def tags(a,b,bank):
    loss=(a@bank.T-b.reshape(-1,1))**2
    chosen=window(loss).round(11).argmin(1)
    return bank.argmax(1)[chosen].reshape(28,28),chosen
def place(old,cur,motion,local):
    y,x=np.nonzero(old)
    u,v=directions[motion].T
    black=np.maximum.reduce([np.roll(cur,d,axis=(0,1)) for d in directions])==0
    valid=black[(y+4*u)%28,(x+4*v)%28]
    img=local.copy()
    np.maximum.at(img,((y+5*u)[valid]%28,(x+5*v)[valid]%28),old[y[valid],x[valid]])
    return img
def forecast(history,bank):
    X=patches(history[[0,4,5]])
    old,cur=history[1],history[5]
    past,_=tags(X[0],old,bank)
    fixed,_=tags(X[0],old,np.eye(9))
    now,idx=tags(X[1],cur,bank)
    local=np.clip((X[2]*bank[idx]).sum(1),0,1).reshape(28,28)
    y,x=np.nonzero(old);a,b=np.nonzero(cur)
    tag=past[y,x];active=now[a,b]
    dy,dx=directions[tag].T;u,v=directions[active].T
    key=past[(a-4*u)%28,(b-4*v)%28]
    near=(abs((y[:,None]+4*dy[:,None]-a+14)%28-14)<=6)&(abs((x[:,None]+4*dx[:,None]-b+14)%28-14)<=6)
    votes=np.eye(9)[active]*cur[a,b,None]
    picks=[];images=[]
    for ok in (near&(tag[:,None]==key),near,near&(tag[:,None]==(key+1)%9)):
        scores=ok.astype(float)@votes
        choice=np.where(scores.max(1)>0,scores.argmax(1),tag)
        picks.append(choice);images.append(place(old,cur,choice,local))
    images.extend([place(old,cur,tag,local),place(old,cur,fixed[y,x],local),local,cur])
    return np.stack(images),dict(past=past,now=now,chosen=idx,picks=np.array(picks),key=key)
