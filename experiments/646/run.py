from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r646.laws import Recognize
def source(k):
    r=np.random.default_rng([646,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();new=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    law=np.zeros((4104,4),int);phase=np.zeros_like(law)
    for j in range(3):
        t=r.integers(1664,1856);v=1
        while t<4104:
            law[t:,j]=v%2;phase[t:t+32,j]=1 if v==1 else 2 if v%2 else 3
            t+=r.integers(160,288);v+=1
    W=r.normal(size=(4104,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((4104,4))<.04
    for t in range(1,4104):
        W[t,~reset[t]]=(W[t-1,:,None]@np.where(law[t,:,None,None],new,F))[:,0][~reset[t]]
    X=np.stack([r.normal(size=(4104,256,4)),r.choice([-1.,1.],(4104,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,4104,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(4096)] for j in range(2)])
    return groups,refs,R,X,Y,I,law,phase
def aggregate(cost,phase):
    ans=[]
    for a in range(2):
        for h in range(3):
            V=cost[1536:,a,h]
            for mask in [np.tile([1,1,1,0],(len(V),1)).astype(bool),np.tile([0,0,0,1],(len(V),1)).astype(bool),*[phase[1536:4096]==i for i in (1,2,3)]]:
                x=V[mask].sum(0);ans.append(x[:7]/x[7])
    v=np.array(ans)
    return np.vstack([v,*[v[j+3]-v[j+2] for j in range(0,30,5)]])
def run(k):
    g,refs,R,X,Y,I,law,phase=source(k);u=Recognize(refs)
    live=np.random.default_rng([646,k,1]).integers(2,size=4096);live[1536:]=k%2
    hist=[];cases={};slots=[]
    groups=np.eye(4)[g]
    for t,a in enumerate(live):
        x=X[a,t];J=I[a,t];label=law[t,g[a,refs[a]]]
        st=u.issue(a,x,J,Y[a,t,J],label)
        loss=[]
        for off,d in enumerate((a,1-a)):
            z=st if not off else st@u.translate[d][0].W
            _,idx,ok=u.ties[d].routing()
            q=X[d,[t,t+1,t+8]];target=Y[d,[t,t+1,t+8]]
            pred=(z.reshape(3,7,32,4)[:,:,idx]*q[:,None]).sum(3)*ok
            e=(pred-target[:,None])**2;valid=np.ones((3,256))
            if not off:valid[0,J]=0
            row=(np.concatenate([e*valid[:,None],valid[:,None]],1)@groups[d]).transpose(0,2,1)
            loss.append(row)
            if t>=1536:
                for p in np.unique(phase[t]):
                    sites=phase[t,g[d]]==p
                    key=(off,int(p));diff=(e[2,0]-e[2,3])[sites].mean()
                    if key not in cases or diff>cases[key][0]:
                        item=dict(t=t,q=q,target=target,pred=pred,x=x[J],y=Y[a,t,J],I=J,live=int(a),site=int(np.where(sites)[0][0]),st=st[:,0],slots=u.mem[a].selected)
                        cases[key]=(diff,item if key not in cases else cases[key][1],item)
        slots.append(u.mem[a].selected.copy())
        hist.append(loss);u.update(a,x,Y[a,t],label)
    hist=np.stack(hist);avg=aggregate(hist,phase)
    peak=(hist[:,0,0,:,0].sum(1)/248).max()
    return dict(k=k,cost=avg,peak=peak,phase=phase,law=law,slots=slots,group=g[k%2,refs[k%2]],win=avg[:,0]<avg[:,3],samples=[v for j in sorted(cases) for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([646,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

