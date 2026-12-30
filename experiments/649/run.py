from pathlib import Path
import numpy as np,json,sys,importlib
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r646.laws import Recognize
def source(k):
    r=np.random.default_rng([649,k]);g=4
    groups=np.array([r.permutation(256)%4 for _ in range(2)])
    refs=np.array([r.choice(256,32,replace=False) for _ in range(2)])
    def matrix():return np.linalg.qr(r.normal(size=(4,4,4)))[0]*r.choice([-1,1],(4,1,4))
    F=matrix();new=matrix();R=np.stack([np.tile(np.eye(4),(4,1,1)),matrix()])
    law=np.zeros((5672,4),int);phase=np.zeros_like(law)
    for j in (0,2,3):
        law[1664:,j]=np.cumsum(r.random(5672-1664)<.008)%2
    law[48:,1]=law[:-48,0]
    W=r.normal(size=(5672,4,4));W/=np.linalg.norm(W,axis=2,keepdims=True)
    reset=r.random((5672,4))<.04
    for t in range(1,5672):
        W[t,~reset[t]]=(W[t-1,:,None]@np.where(law[t,:,None,None],new,F))[:,0][~reset[t]]
    X=np.stack([r.normal(size=(5672,256,4)),r.choice([-1.,1.],(5672,256,4))])
    S=(W[None,:,:,None,:]@R[:,None])[:,:,:,0,:]
    Y=np.stack([(X[j]*S[j][:,groups[j]]).sum(2) for j in range(2)])+.1*r.normal(size=(2,5672,256))
    I=np.array([[r.choice(256,8,replace=False) for t in range(5664)] for j in range(2)])
    return groups,refs,R,X,Y,I,law,phase,np.stack([F,new])
from pm7.integrated.r649.feedback import Return
def aggregate(Z,law):
    flip=law[1:,1]!=law[:-1,1];recent=np.convolve(np.r_[False,flip],np.ones(8),'full')[3584:5632]>0
    ans=[]
    for j in range(2):
        for h in range(3):
            v=Z[:,j,h]
            for m in [v[:,1],v[:,2:].reshape(-1,10),v[:,0],v[recent,1],v[~recent,1]]:
                x=m.sum(0);ans.append(x[:-1]/x[-1])
    return np.stack(ans)
def run(k):
    g,refs,R,X,Y,I,law,_,M=source(k);u=Recognize(refs);b=[Return(k),Return(k)]
    live=np.random.default_rng([649,k,1]).integers(2,size=5632);live[1536:]=k%2
    hist=[];cases={};trace=[];diag=[];peak=0;groups=np.eye(4)[g];dummy=np.zeros(32,int)
    for t,a in enumerate(live):
        x=X[a,t];J=I[a,t];y=Y[a,t]
        F=u.mem[a].predictors(u.F[a],dummy)[0]
        out=b[a].issue(u,a,x,J,y[J],F)
        if out is None:
            st=u.issue(a,x,J,y[J],dummy)[:,:1]
        else:st,w,cache,p=out
        _,idx,ok=u.ties[a].routing()
        peak=max(peak,np.delete(((x*st[0,0].reshape(32,4)[idx]).sum(1)*ok-y)**2,J).mean())
        if t>=3584:
            assert out is not None
            loss=[];trace.append(w[0]);diag.append(w)
            for off,d in enumerate((a,1-a)):
                msg=st if not off else st@u.translate[d][0].W
                _,idx,ok=u.ties[d].routing()
                target=Y[d,[t,t+1,t+8]];q=X[d,[t,t+1,t+8]]
                pred=(msg.reshape(3,8,32,4)[:,:,idx]*q[:,None]).sum(3)*ok
                pred=np.concatenate([pred,np.zeros((3,1,256))],1)
                e=(pred-target[:,None])**2;valid=np.ones((3,256))
                if not off:valid[0,J]=0
                row=(np.concatenate([e*valid[:,None],valid[:,None]],1)@groups[d]).transpose(0,2,1)
                loss.append(row)
                flip=law[t,1]!=law[t-1,1]
                key=2*off+int(flip);diff=row[0,1,0]-row[0,1,1]
                if key not in cases or diff>cases[key][0]:
                    item=dict(t=t,q=q,target=target,pred=pred,x=x[J],y=y[J],I=J,live=int(a),site=int(np.where(g[d]==1)[0][0]),st=st[:,0],p=p,w=w)
                    cases[key]=(diff,item if key not in cases else cases[key][1],item)
            hist.append(loss)
        if out is not None:b[a].update(x,y,cache)
        u.update(a,x,y,dummy)
    hist=np.stack(hist);avg=aggregate(hist,law)
    return dict(k=k,cost=avg,law=law,trace=trace,mean=np.mean(diag,0),refgroup=g[k%2,refs[k%2]],peak=peak,win=avg[:,0]<avg[:,1],samples=[v for j in range(4) for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([649,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

