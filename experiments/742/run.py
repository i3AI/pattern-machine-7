import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import base64,zlib
def stream(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    return np.vstack([np.stack([bits[:34816].reshape(34,1024,8),img[:34816].reshape(34,1024,8)],1).reshape(-1,8),bits[34816:34820]]).reshape(-1,32)
from pm7.integrated.r742.unit import Bank
def schedule(k,o):
    a,b=stream(k)[:-1].reshape(34,2,256,32).transpose(1,0,2,3)[[o,1-o]]
    masks=np.random.default_rng([742,k,o]).random((44,251,4)).argsort(2)<2
    return np.concatenate([a[:12],b[:20],a[12:24]]),masks
def run(k):
    scores=[];cases=[];saved=[];loss=[]
    for o in range(2):
        net=Bank();seq,masks=schedule(k,o)
        net.learn(seq[0])
        for t in range(1,44):
            x=seq[t];mask=masks[t];p,inputs=net.predict(x,mask)
            y=np.hstack([x[4:-1],x[5:],x[5:,:8]])
            err=(p-y[:,None])**2
            e=np.stack([(err[:,:,:32]*np.repeat(~mask,8,axis=1)[:,None]).sum(2)/16,err[:,:,32:64].mean(2),err[:,:,64:].mean(2)])
            loss.append(e.mean(1))
            if 28<=t<36:
                saved.append(p)
                if t%4==0:group=[];worst=-1
                group.append(e)
                def ex(j):return dict(t=t,j=int(j),past=x[j:j+4],mask=mask[j],y=y[j],p=p[j],inputs=inputs[j])
                if t%4==0:cases.append([ex(0),None])
                j=e[0,:,0].argmax()
                if e[0,j,0]>worst:cases[-1][1]=ex(j);worst=e[0,j,0]
                if t%4==3:scores.extend(np.concatenate(group,1))
            net.learn(x)
    np.save(here/f'pred{k}.npy',np.stack(saved))
    scores=np.stack(scores);cost=scores.mean(1)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],loss=np.array(loss).reshape(2,43,3,7)),scores
def stats(a):
    idx=np.random.default_rng([742,1]).integers(0,12,(50000,12))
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
