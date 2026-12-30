import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    n=256*136;j=((n+13)//14)*14
    return [(bits[:n],bits[n:]),(img[:n],img[j:j+24*136])]

from pm7.integrated.r708.unit import Net
def run(k):
    Y=streams(k)
    net=Net()
    scores=np.zeros((2,2,68,2,8))
    counts=np.zeros((2,2,3,2),int)
    cases=[None,None]
    old=np.zeros((3,2),int)
    for v in range(2):
        for i in (k%2,1-k%2):
            worst=-1
            for t,x in enumerate(Y[i][0].reshape(2,68,256,8)[v]):
                p,y,xx,n,traces=net.step(x)
                err=((p-y[:,None])**2).mean(3)
                scores[i,v,t]=err.mean(0).T
                counts[i,v]+=np.array(n)-old
                old=np.array(n)
                if v:
                    def sample(j):
                        return dict(t=t,j=int(j),x=x[j],future=x[j+1:j+17],y=y[j],p=p[j],inputs=[u[j,9:] for u in xx],events=traces)
                    if not t:cases[i]=[sample(33),None]
                    j=err[:,0,1].argmax()
                    if err[j,0,1]>worst:
                        worst=err[j,0,1];cases[i][1]=sample(j)
    def avg(v,t):return scores[:,v,t].mean(1).reshape(4,8)
    cost=avg(1,slice(None))
    return dict(k=k,data=cases,cost=cost,counts=counts,first=avg(0,slice(None)),early=avg(1,slice(8)),late=avg(1,slice(34,None)),win=cost[:,0]<cost[:,3]),scores
def stats(a):
    idx=np.random.default_rng([708,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
