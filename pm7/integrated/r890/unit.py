from pm7.integrated.r881.unit import fit
import numpy as np
def directions(x,m,base,executed,proposal):
    T,n=base.shape
    count=m.reshape(T,8,n).sum(1);seen=count>0
    lab=((x*m).reshape(T,8,n).sum(1)/count.clip(1)-base)*seen
    votes=np.zeros((4,T,n));target=np.zeros_like(votes)
    shifts=np.zeros((T,5,n));bias=np.zeros((T,n))
    dirs=[];contacts=[]
    for t in range(32,T,32):
        h=slice(max(0,t-512),t);l=slice(t,t+32)
        w,b=fit(np.broadcast_to(executed[h],(n,len(executed[h]),executed.shape[1])),seen[h].T,lab[h].T)
        unit=w/np.linalg.norm(w,axis=1,keepdims=True).clip(1e-12)
        axis=abs(w).argmax(1)
        snap=np.eye(w.shape[1])[axis]*np.sign(w[np.arange(n),axis,None])
        dirs.append(unit)
        for q,d in enumerate([unit,snap]):
            j=2*q
            cos=abs(d@d.T)
            np.fill_diagonal(cos,-1)
            ids=cos.argsort(1)[:,-5:]
            if not q:contacts.append(ids)
            mat=np.eye(n);np.put_along_axis(mat,ids,1.,1)
            v=lab[l]*(executed[l]@d.T)
            den=(seen[l]@mat.T).clip(1)
            votes[j,l]=(v@mat.T)/den
            target[j,l]=v
            if not q:
                votes[1,l]=v;votes[3,l]=lab[l]@mat.T/den
                target[1,l]=target[3,l]=v
        if t<64:continue
        past=np.arange(max(0,t-256),t+32)
        start=past[0]-16 if past[0]>=16 else 0
        cs=np.pad(votes[:,start:t+32].cumsum(1),((0,0),(1,0),(0,0)))
        u=past-start
        a=np.stack([(cs[:,u]-cs[:,(u-L).clip(0)])/L for L in [1,4,16]],-1).transpose(0,2,1,3)
        hist=slice(past[0],t)
        slope,offset=fit(a[:,:,:-32],seen[hist].T,target[:,hist].transpose(0,2,1))
        est=((a[:,:,-32:]@slope[...,None])[...,0]+offset).transpose(2,0,1)
        shifts[l,:4]=est*(proposal[l]@unit.T)[:,None]
        shifts[l,2]=est[:,2]*(proposal[l]@snap.T)
        shifts[l,4]=proposal[l]@w.T
        bias[l]=b[:,0]
    return dict(shifts=shifts,bias=bias,dirs=np.stack(dirs),contacts=np.stack(contacts),votes=votes)

