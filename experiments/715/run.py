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

from pm7.integrated.r715.unit import Net
def run(k):
    Y=streams(k)
    scores=np.zeros((2,272,2,8));cases=[]
    for i in range(2):
        net=Net(k,i)
        worst=-1
        for t,x in enumerate(Y[i][0].reshape(-1,128,8)):
            s,a,stale,p,z=offer=net.issue(x)
            y=np.stack([x[1:122],sum(x[u:u+121] for u in range(4,8))/4],1)
            err=((p-y[:,:,None])**2).mean(3)
            n=1+int(t>=136)
            scores[i,t,:n]=err[:,:n].mean(0)
            if t>=204:
                def save(q):
                    return dict(t=t,j=int(q),x=x[q],p=p[q],y=y[q],future=x[q+1:q+8],inputs=[m[q,9:11] if j!=3 else m[q,9:] for j,m in enumerate(a)],past=z[q],slow=s[0,q])
                if t==204:cases.append([save(31),None])
                q=err[:,1,0].argmax()
                if err[q,1,0]>worst:
                    worst=err[q,1,0];cases[-1][1]=save(q)
            net.learn(y,offer,t>=136)
    cost=scores[:,204:].mean(1).reshape(4,8)
    return dict(k=k,data=cases,cost=cost,first=scores[:,:136,0].mean(1),early=scores[:,136:204].mean(1).reshape(4,8),win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([715,1]).integers(0,12,(50000,12))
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
