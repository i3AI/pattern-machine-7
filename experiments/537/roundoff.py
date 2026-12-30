"""Exploratory audit of pre-return filter selection after exact subtraction."""
from run import *
from pm7.integrated.r529.scale import unit,patches
for k in range(12):
    y,c,E,b,a,s=parent.world(k)
    for i in (0,1):y[1+2*i::4]-=a[:,None,None]*E[i,b]
    for t,((f,idx,B),(g,jdx,D)) in enumerate(zip(unit(y[:400],1,1,k,0),unit(c[:400],1,1,k,0))):
        if k==11 and t in (308,309,313,394,395):
            n=np.linalg.norm(B[:,None]-D[None],axis=2)
            print(t,"worst distance to closest filter",n.min(1).max(),n.min(0).max())
        if abs(f-g).max()<1e-9:continue
        print('world/frame',k,t,'pixels',np.sum(abs(f-g)>1e-9),'bank delta',abs(B-D).max())
        l=abs(f-g).argmax();u,v=divmod(l,28)
        for xx,M in ((y,B),(c,D)):
            X=patches(xx[t-1:t])[0]
            err=((X@M.T-xx[t].reshape(-1,1))**2).reshape(28,28,-1)
            val=sum(err[(u+i)%28,(v+j)%28] for i in range(-3,4) for j in range(-3,4))
            print('filter ids',idx[l],jdx[l],'errors',val[idx[l]],val[jdx[l]],'gap',val[idx[l]]-val[jdx[l]])

