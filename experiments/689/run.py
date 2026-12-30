from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r689.unit import Net
import copy
def world(k,swap):
    r=np.random.default_rng([689,k])
    pairs=r.permutation(24).reshape(12,2);src=np.zeros(24,int);src[pairs[6:].ravel()]=1
    src=src^swap;orient=r.choice([-1,1],24)
    mate=np.empty(24,int);mate[pairs]=pairs[:,::-1]
    n=320*16;shape=(n,32,2)
    reset=r.random(shape)<[.04,.22];reset[0]=True
    u=r.choice([-1,1],shape)
    state=u[np.maximum.accumulate(np.where(reset,np.arange(n)[:,None,None],0),axis=0),np.arange(32)[:,None],np.arange(2)]
    panel=r.integers(2,size=(256,1,32,12))
    j=r.integers(12,size=(256,16,32))
    x=pairs[j,np.take_along_axis(panel,j[...,None],axis=-1)[...,0]]
    x=np.vstack([x.reshape(-1,32),r.integers(24,size=(1024,32))])
    def read(i):return state[np.arange(n)[:,None],np.arange(32),src[i]]*orient[i]*np.where(r.random(i.shape)<.9,1,-1)
    return src,[v.reshape(320,16,32) for v in [x,read(x),mate[x],read(mate[x])]]
def trial(k,swap):
    src,(X,Y,T,Z)=world(k,swap)
    net=Net(k,src)
    for j in range(256):net.block(X[j],Y[j],T[j],True)
    net.cluster()
    # Reconstitute only the clustering control's filter after fitting it.
    p=net.p.copy()
    for j in range(256):net.block(X[j],Y[j],T[j],False)
    net.p[:5]=p[:5]
    nets=[net,copy.deepcopy(net),copy.deepcopy(net)]
    examples=[];worst=-1;H=[]
    for j in range(256,320):
        x,y,t,z=X[j],Y[j],T[j],Z[j]
        pred,V=net.block(x,y,t,False)
        iso=[a.block(x,y,t,False,src[x]==l)[0] for l,a in enumerate(nets[1:])]
        loss=(np.stack([pred,np.where(src[x],iso[1],iso[0])])-(z>0))**2
        H.append(loss.mean((2,3)))
        if loss[0,0].max()>worst:
            def sample(i,l):
                return dict(block=j,t=int(i),lane=int(l),x=int(x[i,l]),y=int(y[i,l]),target=int(t[i,l]),truth=int(z[i,l]),p=pred[:,i,l],V=[v[:,:,i,l] for v in V])
            if not examples:examples.append(sample(0,0))
            examples[1:]=[sample(*np.unravel_index(loss[0,0].argmax(),(16,32)))];worst=loss[0,0].max()
    acc=(net.w.argmax(1)==src).mean(1)
    return dict(src=src,w=net.w,examples=examples,acc=np.maximum(acc,1-acc)),np.stack(H)
def run(k):
    data,H=zip(*(trial(k,s) for s in [0,1]));H=np.stack(H);cost=H.mean((0,1))
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),H
def stats(rows):
    idx=np.random.default_rng([689,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

