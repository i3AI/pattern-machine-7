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

from pm7.integrated.r705.unit import Memory,evaluate
def run(k):
    streams_=streams(k)
    main=Memory();sep=[Memory(),Memory()]
    cases=[None,None];switch=[]
    scores=np.zeros((2,128,2,9))
    for v in range(2):
        for i in [k%2,1-k%2]:
            r=np.random.default_rng([705,k,i,v])
            worst=-1
            for t,b in enumerate(streams_[i][0].reshape(2,128,136,8)[v]):
                if v:
                    h,x,m,z=[b[j:j+128] for j in range(4)]
                    g=r.normal(size=(128,2,8));g/=np.linalg.norm(g,axis=2,keepdims=True)
                    a=main.offer(h,g);s=sep[i].offer(h,g)
                    ix,p=evaluate(a,s,x,r)
                    switch.append((ix[:,0,0]!=ix[:,1,0]).mean())
                    y=(g*(z-h)[:,None]).sum(2)
                    reg=abs(y[:,:,None])-y[:,:,None]*np.where(p>=0,1,-1)
                    scores[i,t]=[reg.mean((0,1)),((y[:,:,None]-p)**2).mean((0,1))]
                    def save(j):
                        return dict(t=t,j=int(j),h=h[j],x=x[j],m=m[j],z=z[j],g=g[j],target=y[j],p=p[j],ix=ix[j],u=a['u'][j],var=a['var'],cov=a['cov'][j],base=a['base'][j],pred=a['x'][j])
                    if not t:cases[i]=[save(31),None]
                    j=reg[:,0,0].argmax()
                    if reg[j,0,0]>worst:
                        worst=reg[j,0,0];cases[i][1]=save(j)
                main.learn(b);sep[i].learn(b)
    cost=scores.mean(1).reshape(4,9)
    return dict(k=k,data=cases,cost=cost,early=scores[:,:16].mean(1).reshape(4,9),switch=np.mean(switch),win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([705,1]).integers(0,12,(50000,12))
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
