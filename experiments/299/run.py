from pathlib import Path
import sys,json,numpy as np,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.v1 import Network
from pm7.transfer_v1 import advance
from pm7.memory_v1 import Episodes
from pm7.messages_v1 import Pair,Message,histories
base=runpy.run_path(str(here.parent/'296/run.py'))
worlds=base['worlds']
def targets(x,t):
    return np.hstack([x[t[:,None]+np.arange(8,16)].mean(1),x[t+5]])
def keys(x,t,pair,direct,pca,old):
    f,s=pair.encode(x,t)
    return dict(both=np.hstack([f,s]),fast=f,slow=s,v1=old,direct=direct.encode(x)[t-19],pca=pca.encode(x)[t-19],pool=histories(x,8)[t-8].reshape(-1,2,4,8).mean(2).reshape(-1,16),history=histories(x,8)[t-8],long=histories(x,19)[t-19])
def evaluate(A,B,Y,Z,u):
    scores={}
    for k in ['constant',*A]:
        if k=='constant':p=np.broadcast_to(Y.mean(0),Z.shape)
        else:
            x=A[k];q=B[k];mem=Episodes(1024,x.shape[1],16)
            for a,y in zip(x,Y):mem.add(a,y)
            p=mem.predict(q)
            assert np.allclose(p[0],Y[np.argsort(((x-q[0])**2).sum(1))[:16]].mean(0))
        delta=p-Z
        loss=np.array([(delta[:,:8]**2).mean(),((delta[:,:8]@u)**2).mean(),(delta[:,8:]**2).mean()])
        scores[k]=dict(loss=loss,pred=p[:4],relative=loss/(scores['constant']['loss'] if scores else loss))
    return scores
def run():
    seeds=range(29900,29920)
    X,Y,Z=[np.concatenate([base['generate'](s+off)[0] for s in seeds]) for off in [0,100000,200000]]
    net=Network(len(X),8)
    for v in X.transpose(1,0,2):net.observe(v,np.ones(len(v),bool))
    def rollout(x,stride):
        t=np.arange(128,4081,stride);old=[]
        for i,v in enumerate(x.transpose(1,0,2)):
            if i>=128 and i<=4080 and i%stride==0:old.append(np.hstack([net.fast.forecast,net.slow.forecast]))
            advance(net,v)
        return t,np.stack(old,1)
    a,first=rollout(Y,4);b,last=rollout(Z,16)
    rows=[]
    for j,(x,y,z) in enumerate(zip(X,Y,Z)):
        seed=seeds[j//3];w=j%3
        if not w:rows.append(dict(seed=seed))
        pair=Pair(x);direct=Message(x,19,(1,2,4,8,16),16);pca=Message(x,19,(),16)
        A=keys(y,a,pair,direct,pca,first[j]);B=keys(z,b,pair,direct,pca,last[j])
        for i in [0,117,247]:
            f,s=pair.encode(z[b[i]-20:b[i]],np.array([20]))
            assert np.allclose(np.hstack([f,s]),B['both'][i])
        u=np.random.default_rng([seed,w,297]).normal(size=8);u/=np.linalg.norm(u)
        goal=targets(z,b);scores=evaluate(A,B,targets(y,a),goal,u)
        r={k:m['relative'] for k,m in scores.items()}
        f,blocks=pair.layers(z)
        examples={}
        for k,unit,stream,t in [('fast',pair.fast,z,b[:4]),('slow',pair.slow,blocks,b[:4]//4-1),('direct',direct,z,b[:4])]:
            h=histories(stream,unit.length)[t-unit.length]
            examples[k]=dict(pred=unit.reg.predict(h)[:,:8],actual=stream[t])
        rows[-1][worlds[w]]=dict(models=scores,query=u,truth=goal[:4],inputs={k:v[:4] for k,v in B.items()},local=examples,
        keep=max(r['both'])<=.8 and max((r['both']-r['history'])[[0,2]])<=.05,
        recur=all(min((r[k]-r['both'])[[0,2]])>=.03 for k in ['fast','direct']))
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
