from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r656.link import View,Link,features
from concurrent.futures import ProcessPoolExecutor
N=6144
def source():
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    bits=np.unpackbits(np.frombuffer((here.parent/'618/corpus.txt').read_bytes()[60*N:72*N],np.uint8)).reshape(12,-1,4)-.5
    X=np.zeros((4*N,24,4))
    for k in range(12):
        img=pix[k,np.random.default_rng([651,k]).permutation(3072)[1255:1506]].reshape(-1,4)[:2*N]/255-.5
        a,b=(bits[k],img) if k%2==0 else (img,bits[k])
        X[:,k]=np.vstack([a[:N],b[:N],a[N:],b[N:]]);X[:2*N,k+12]=a
    return X

def stream(k):
    return source()[:,k].reshape(-1,4,2).transpose(0,2,1)
def simulate(k,x):
    V=[View(),View()];L=[Link(),Link()];past=[[],[]]
    accept=np.ones(x.shape[:2],bool)
    for j in range(4):accept[j*3072+2242:j*3072+2882,(k+j//2)%2]=False
    H=np.zeros((4,307,2,8));samples={};trace=[]
    for j in range(4):
        for b in range(307):
            t=j*3072+2+b*10;u=t+np.arange(8)
            valid=[t>=4 and accept[t-4:t+10,d].all() for d in range(2)]
            X={};Y={};info={};F={}
            for d in range(2):
                f=np.zeros((8,25))
                if valid[d]:
                    X[d]=np.stack([np.column_stack([np.ones(8)]+[x[u+l,d] for l in js]) for js in [(-4,-3,-2,-1),(-2,-1,1,2)]])
                    Y[d]=x[u,d]
                    info[d]=V[d].read(X[d])
                    F[d]=features(X[d][0],Y[d],*info[d][1:],past[d][0] if len(past[d])==8 else f)
                    f=F[d][0]
                past[d]=(past[d]+[f])[-8:]
            trace.append([a.m.i for a in V])
            for d in range(2):
                s=1-d
                if not valid[s] or (not valid[d] and accept[t,d]):continue
                local=info[d][0] if valid[d] else np.tile(V[d].total/max(V[d].count,1),(8,1))
                pred,plain,w=L[d].predict(F[s],local,valid[d])
                truth=x[u,d]
                loss=((pred-truth)**2).mean((1,2))
                H[j,b,d]=np.r_[loss,1.]
                if b>=104:
                    phase=0 if b<224 else 1 if b<288 else 2
                    key=(j,phase);diff=loss[0]-loss[2]
                    if key not in samples or diff>samples[key][0]:
                        item=dict(t=t,d=d,msg=info[s][1],slot=int(info[s][2]),f=F[s][:,0],q=X[d][1,0] if valid[d] else None,plain=plain[:,0],w=w,pred=pred[:,0],target=truth[0])
                        samples[key]=(diff,item if key not in samples else samples[key][1],item)
                if valid[d]:L[d].add(F[s],plain,Y[d])
            for d in X:V[d].learn(X[d],Y[d])
    def cost(visits,a,b):
        v=H[visits,a:b].sum((0,1,2))
        return v[:-1]/v[-1]
    scores=np.stack([cost([j for j in visits if (k+j)%2==d],a,b) for visits,a,b in [(range(4),224,288),(range(4),104,224),(range(4),288,307),(range(2),224,288),(range(2,4),224,288)] for d in range(2)])
    return dict(k=k,cost=scores,trace=trace,win=scores[:,0]<scores[:,2],samples=[a for j in range(4) for p in range(3) for a in samples[j,p][1:]]),H
def run(k):return simulate(k,stream(k))
def stats(rows):
    idx=np.random.default_rng([656,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

