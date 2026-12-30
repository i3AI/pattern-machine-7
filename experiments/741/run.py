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
from pm7.integrated.r741.unit import forecast
def run(k):
    x=stream(k)
    masks=np.random.default_rng([741,k]).random((68,256,4)).argsort(2)<2
    cases=[[None,None],[None,None]];scores=[];worst=[-1,-1];saved=[]
    for t in range(1,68):
        n=t*256;b=max(0,n-2048);mask=masks[t]
        p,inputs=forecast(x[b:n],x[b:n+256],mask)
        if t<52:continue
        cur=x[n:n+256];f=x[n+1:n+257]
        y=np.hstack([cur,f,f[:,:8]])
        err=(p-y[:,None])**2
        e=np.stack([(err[:,:,:32]*np.repeat(~mask,8,axis=1)[:,None]).sum(2)/16,err[:,:,32:64].mean(2),err[:,:,64:].mean(2)])
        scores.append(e);saved.append(p)
        d=t%2
        def ex(j):
            return dict(t=t,j=int(j),past=x[n+j-12:n+j],mask=mask[j],y=y[j],p=p[j],inputs=[v[j] for v in inputs])
        if t<54:cases[d][0]=ex(0)
        j=e[0,:,0].argmax()
        if e[0,j,0]>worst[d]:cases[d][1]=ex(j);worst[d]=e[0,j,0]
    np.save(here/f'pred{k}.npy',np.stack(saved))
    scores=np.stack(scores).reshape(8,2,3,256,7).transpose(1,2,0,3,4).reshape(6,2048,7)
    cost=scores.mean(1)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([741,1]).integers(0,12,(50000,12))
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
