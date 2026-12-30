from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r643.alternate import *
def source(k):
    r=np.random.default_rng([643,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    W=r.normal(size=(3080,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((3080,4))<.04
    for t in range(1,3080):
        W[t,~reset[t]]=(W[t-1,:,None]@F)[:,0][~reset[t]]
    X=np.stack([r.normal(size=(3080,256,4)),r.choice([-1.,1.],(3080,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,3080,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(3072)] for j in range(2)])
    return groups,refs,R,X,Y,I
def align(g,refs,R,d):
    h=[g[j,refs[j]] for j in range(2)]
    eq=h[d][:,None]==h[1-d]
    return eq.argmax(1),eq.any(1),R[1-d,h[d]].transpose(0,2,1)@R[d,h[d]]
def run(k):
    g,refs,R,X,Y,I=source(k);u=[Sensor(v) for v in refs];B=[Pair(),Pair()]
    live=np.random.default_rng([643,k,1]).integers(2,size=3072)
    live[1536:2048]=1;live[2048:2560]=0
    hist=[];cases={};prev=None;counts=[]
    for t,a in enumerate(live):
        if t in (1536,2048):counts.append(B[1-a].count)
        d=1-a;src=u[a];dst=u[d];q=X[:,[t,t+1,t+8]]
        now,fresh=src.sense(X[a,t],I[a,t],Y[a,t,I[a,t]])
        pred,_=src.predict(np.stack([now,fresh,np.zeros_like(now)]),q[a])
        loss=np.zeros((3,10))
        if 1536<=t<2560:
            old=prev[0] if live[t-1]==a else np.zeros_like(now)
            z,last,base,shortcut=B[d].apply(now,fresh,old)
            idx,valid,M=align(g,refs,R,d)
            oracle=(now[idx,None,:]@M)[:,0]*valid[:,None]
            states=np.stack([z,last,dst.p,np.zeros_like(now),base,oracle,shortcut])
            out,_=dst.predict(states,q[d]);target=Y[d,[t,t+1,t+8]]
            loss[:,:7]=np.square(out-target[:,None]).mean(2)
            diff=loss[0,0]-loss[0,6]
            if d not in cases or diff>cases[d][0]:
                item=dict(t=t,q=q[d],target=target,pred=out,now=now,translated=z,x=X[a,t,I[a,t]],y=Y[a,t,I[a,t]],I=I[a,t],index=dst.links.routing()[1])
                cases[d]=(diff,item if d not in cases else cases[d][1],item)
        target=Y[a,[t,t+1,t+8]]
        e=np.square(pred-target[:,None]);loss[:,7:]=e.mean(2)
        loss[0,7:]=np.delete(e[0],I[a,t],axis=1).mean(1)
        if t in (1024,2560):cases[t]=dict(t=t,q=q[a],target=target,pred=pred,x=X[a,t,I[a,t]],y=Y[a,t,I[a,t]],I=I[a,t])
        z=src.advance(X[a,t],Y[a,t],now);dst.advance()
        if prev is not None and live[t-1]!=a:B[a].add(prev[1],prev[0],z)
        prev=z,(z[:,None]@src.F[0])[:,0]
        hist.append(loss)
    hist=np.stack(hist)
    avg=np.concatenate([hist[t:t+512,:,:7].mean(0) for t in (1536,2048)]+[np.pad(hist[t:t+512,:,7:].mean(0),((0,0),(0,4))) for t in (1024,2560)])
    return dict(k=k,cost=avg,counts=counts,live=live,win=avg[:,0]<avg[:,1],samples=[v for j in range(2) for v in cases[j][1:]]+[cases[1024],cases[2560]]),hist
def stats(rows):
    idx=np.random.default_rng([643,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

