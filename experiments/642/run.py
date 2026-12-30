from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r642.relay import *
def source(k):
    r=np.random.default_rng([642,k]);g=4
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
    g,refs,R,X,Y,I=source(k);u=[Array(v) for v in refs];B=Bridge()
    hist=[];cases={};maps=[];quality=[]
    for t in range(3072):
        d=0 if 1536<=t<2048 else 1 if 2048<=t<2560 else -1
        if t==1536:
            maps=[B.read(j) for j in range(2)]
            quality=[np.mean(g[j,refs[j]]==g[1-j,refs[1-j,maps[j][0]]]) for j in range(2)]
        live=[j for j in range(2) if j!=d];q=X[:,[t,t+1,t+8]];issued={};loss=np.zeros((2,3,8))
        for j in live:
            now,fresh=u[j].sense(X[j,t],I[j,t],Y[j,t,I[j,t]])
            out,z=u[j].predict(np.stack([now,fresh,np.zeros_like(now)]),q[j])
            issued[j]=now,fresh,out,z
        if d>=0:
            a=1-d;idx,valid,M=align(g,refs,R,d)
            now,fresh=issued[a][:2]
            aligned=(now[idx,None,:]@M)[:,0]*valid[:,None]
            states=transfer(maps[d],now,u[a].previous,fresh,u[d].p,aligned)
            out,z=u[d].predict(states,q[d])
            target=Y[d,[t,t+1,t+8]]
            loss[d]=np.square(out-target[:,None]).mean(2)
            diff=loss[d,0,0]-loss[d,0,5]
            if d not in cases or diff>cases[d][0]:
                item=dict(t=t,q=q[d],target=target,pred=out,ids=maps[d][0],now=now,translated=states[0],x=X[a,t,I[a,t]],y=Y[a,t,I[a,t]],I=I[a,t],index=u[d].links.routing()[1])
                cases[d]=(diff,item if d not in cases else cases[d][1],item)
            u[d].absent()
        fitted=[]
        for j in live:
            now,fresh,out,z=issued[j]
            mask,idx,ok=u[j].links.routing()
            complete=solve(mask.astype(float)@sufficient(X[j,t],Y[j,t]))
            full=u[j].predict(complete[None],q[j])[0]
            p=np.concatenate([out,full],1)
            target=Y[j,[t,t+1,t+8]]
            e=(p-target[:,None])**2
            loss[j,:,:4]=e.mean(2)
            visible=np.zeros(256,bool);visible[I[j,t]]=True
            loss[j,0,:4]=e[0][:,~visible].mean(1)
            if t in (1024,2560):
                cases[2+j+2*int(t>=2560)]=dict(t=t,q=q[j],target=target,pred=p,x=X[j,t,I[j,t]],y=Y[j,t,I[j,t]],I=I[j,t])
            fitted.append(u[j].learn(X[j,t],Y[j,t],now,z[1,0]))
        if d<0:B.add(fitted)
        hist.append(loss)
        if t in (2047,2559):u[d].p.fill(0)
    hist=np.stack(hist)
    avg=np.concatenate([hist[t:t+512,j].mean(0) for t,j in [(1536,0),(2048,1),(1024,0),(1024,1),(2560,0),(2560,1)]])
    return dict(k=k,cost=avg,quality=quality,win=avg[:,0]<avg[:,1],samples=[v for j in range(2) for v in cases[j][1:]]+[cases[j] for j in range(2,6)]),hist
def stats(rows):
    idx=np.random.default_rng([642,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

