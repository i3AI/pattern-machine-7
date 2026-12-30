from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r645.reuse import Reuse
def source(k):
    r=np.random.default_rng([645,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();new=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    W=r.normal(size=(3080,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((3080,4))<.04
    for t in range(1,3080):
        W[t,~reset[t]]=(W[t-1,:,None]@(new if 1536<=t<2304 else F))[:,0][~reset[t]]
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
    g,refs,R,X,Y,I=source(k);u=Reuse(refs)
    live=np.random.default_rng([645,k,1]).integers(2,size=3072);live[1536:2304]=k%2
    hist=[];cases={}
    for t,a in enumerate(live):
        x=X[a,t];J=I[a,t];v=u.correct(a,x,J,Y[a,t,J])
        q=X[a,[t,t+1,t+8]];target=Y[a,[t,t+1,t+8]]
        pred=u.forecast(a,a,v,q)[0][:,[0,3,2,4]]
        err=(pred-target[:,None])**2
        loss=np.zeros((3,11));loss[:,7:]=err.mean(2)
        loss[0,7:]=np.delete(err[0],J,axis=1).mean(1)
        item=None
        if 1536<=t<2304:
            d=1-a
            q=X[d,[t,t+1,t+8]];target=Y[d,[t,t+1,t+8]]
            st=u.states(a,x,J,Y[a,t,J],v)
            idx,valid,M=align(g,refs,R,d)
            aligned=(st[:,0,idx,None,:]@M)[:,:,0]*valid[None,:,None]
            standard=u.forecast(a,d,v,q)[1]
            pred,sent=u.transfer(a,st,aligned,standard,q)
            loss[:,:7]=np.square(pred-target[:,None]).mean(2)
            if t<1600 or t>=1792:
                block=int(t>=1792);diff=loss[2,0]-loss[2,1]
                item=dict(source=st[:,0].reshape(3,128),sent=sent)
        elif 1024<=t<1536 or t>=2560:
            block=2+int(t>=2560);diff=loss[2,7]-loss[2,8];item={}
        if item is not None and (block not in cases or diff>cases[block][0]):
            item.update(t=t,q=q,target=target,pred=pred,x=x[J],y=Y[a,t,J],I=J,live=int(a),v=v)
            cases[block]=(diff,item if block not in cases else cases[block][1],item)
        hist.append(loss);u.learn(a,x,Y[a,t])
    hist=np.stack(hist)
    avg=np.concatenate([hist[1536:1600,:,:7].mean(0),hist[1792:2304,:,:7].mean(0)]+[np.pad(hist[t:t+512,:,7:].mean(0),((0,0),(0,3))) for t in (1024,2560)])
    return dict(k=k,cost=avg,peak=hist[:,0,7].max(),win=avg[:,0]<avg[:,1],samples=[v for j in range(4) for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([645,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

