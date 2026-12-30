import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r781.unit import Unit
names=['Benefit','Regular','Random','Surprise','Change','Age','Direct']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def run(k):
    raw,ids=source(k);u=Unit(k)
    x=np.repeat(raw,np.repeat([1,1,2,2,1],4480),axis=0)
    p,m,b=map(np.vstack,zip(*(u.block(x[t:t+64]) for t in range(0,len(x),64))))
    for name,val in [('p',p),('m',m),('ids',ids)]:np.save(here/f'{name}{k}.npy',val)
    data=[];cost=[];start=0
    for rate in [1,1,2,2,1]:
        end=start+4480*rate
        for j,h in enumerate([1,4]):
            I=np.arange(end-2240*rate+rate-1,end-h,rate)
            e=((p[I,j]-x[I+h,None])**2).mean(2)
            cost.append(e.mean(0))
            def ex(i):
                t=I[i]
                return dict(t=t,x=x[t],held=b[t,:,:16],age=b[t,:,16]*16,pred=p[t,j],true=x[t+h])
            data.append([ex(0),ex(np.argmax(e[:,0]))])
        start=end
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([781,1]).integers(0,12,(50000,12))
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
