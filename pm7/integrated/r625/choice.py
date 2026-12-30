import numpy as np
from pm7.integrated.r622.contexts import Context,I
from pm7.integrated.r614.private import proposals
from pm7.integrated.r620.trust import weights
P=np.arange(3)
def stream(z,p,m,targets,explore,coin):
    u=Context(z[0],0);pair=np.zeros((8,8));source=np.zeros(8)
    G=np.zeros((3,8,2,2));h=np.zeros((3,8,2))
    for i,j in enumerate(targets):
        v=np.setdiff1d(I,j)
        value=np.stack([pair[j].mean(0),source,np.zeros(8)])[:,v]
        pick=v[value.argmax(1)]
        pick[2]=v[coin[i]]
        if explore[i] and i%4!=3:pick[:]=pick[2]
        costs=np.zeros((3,3,5));base=np.zeros(3)
        for t in range(i*8,i*8+8):
            old=u.T;x=z[t];y=z[t+1]
            (out,O,B,_),route=u.issue(t,x,y,p,m[t])
            # Ignore the old four-reader blend entirely. Its state never enters these policies.
            u.G.fill(0);u.h.fill(0)
            w=np.stack([weights(G[l],h[l]) for l in P])
            b=out[3];e=y-b
            label=np.eye(8)[((O-y[:,None])**2).sum(2).argmin(1)]
            tr=np.einsum('js,ijsd->ijd',label-B,proposals(B,O,old))
            co=np.einsum('jd,jdih->ijh',e,u.W)
            d=np.stack([tr,co],2)
            pred=b[j][None,:,None]+np.einsum('pjk,jvkd->pjvd',w[:,j],d[j[:,None],v])
            costs+=((pred-y[j][None,:,None])**2).mean(-1)/8
            base+=(e[j]**2).mean(1)/8
            if t%8==0:ex=dict(x=x,y=y,prior=b[j],weights=w[:,j],forecast=pred,opts=O[j[0]],prob=B[j[0]],correction=d[j[0],v],scores=value)
            selected=d[:,pick].transpose(1,0,2,3).copy()
            selected[P,pick]=0
            G=.99*G+selected@selected.transpose(0,1,3,2)
            h=.99*h+np.einsum('pijd,id->pij',selected,e)
        used=costs[P,:,np.searchsorted(v,pick)]
        gain=base-used
        yield j,v,pick,base,costs,gain,ex
        if i%4!=3:
            pair[j,pick[0]]=.8*pair[j,pick[0]]+.2*gain[0]
            source[pick[1]]=.8*source[pick[1]]+.2*gain[1].mean()
