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

from pm7.integrated.r710.unit import Net
def run(k):
    Y=streams(k)
    scores=np.zeros((3,2,256,2,7));flags=np.zeros((3,2,256,2,3),int)
    cases=[None]*3
    for null in [False,True]:
        net=Net()
        rng=np.random.default_rng([710,k,9])
        for v in range(2):
            for i in ([2] if null else (k%2,1-k%2)):
                worst=-1
                blocks=rng.normal(0,.3,(256,34,4,8)) if null else Y[i][0].reshape(2,128,34,4,8)[v]
                for t,b in enumerate(blocks):
                    h,_,_,z=b.transpose(1,0,2)
                    p,x,local,ext=offer=net.issue(h)
                    y=np.column_stack([z[:27],sum(z[u:u+27] for u in range(4,8))/4])
                    err=((p[:8]-y[:8,None])**2).reshape(8,7,2,8).mean(3)
                    scores[i,v,t]=err.mean(0).T
                    flags[i,v,t]=[local,ext]
                    if v:
                        def save(q):
                            return dict(t=t,j=int(q),h=h[q],y=y[q],p=p[q],inputs=[a[q,9:] for a in x],local=local,ext=ext)
                        if not t:cases[i]=[save(0),None]
                        q=err[:,0,1].argmax()
                        if err[q,0,1]>worst:
                            worst=err[q,0,1];cases[i][1]=save(q)
                    net.learn(y,offer)
    def avg(v):return np.stack([scores[i,v,:n].mean(0) for i,n in enumerate([128,128,256])]).reshape(6,7)
    cost=avg(1)
    return dict(k=k,data=cases,cost=cost,first=avg(0),flags=[flags[i,:,:n].reshape(-1,2,3) for i,n in enumerate([128,128,256])],win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([710,1]).integers(0,12,(50000,12))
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
