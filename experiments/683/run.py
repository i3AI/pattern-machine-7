from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r683.unit import Net,Local
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    n=256*136;j=((n+13)//14)*14
    return [(bits[:n],bits[n:]),(img[:n],img[j:j+24*136])]
def play(nets,y,k,d,train,old=None):
    raw,center=nets
    for net in nets:net.clear()
    def taps(y):return np.lib.stride_tricks.sliding_window_view(np.pad(y,((7,0),(0,0))),8,axis=0)
    x=taps(y);means=center.observe(y);xc=taps(y-means)
    r=np.random.default_rng([682,k,2,d]);H=[];cases=[];worst=-1
    if old is not None:old.clear()
    for t in range(len(y)//136):
        start=136*t;idx=start+np.arange(128);sl=slice(start,start+136)
        target=np.stack([y[idx+1],y[idx+4]],2)
        V=raw.issue(x[sl]);Z=center.issue_centered(xc[sl],means[sl])
        outputs=[Z[-1][:128,0],V[-1][:128,0],np.repeat(means[idx,:,None],2,2),Z[-1][:128,4]]
        if old is not None:
            prev=old.issue(x[sl])
            def apply(msg,reader):return np.einsum('tni,nij->tnj',msg[:128,0],reader.W[0])+reader.bias[0]
            outputs.extend([outputs[1]-raw.bias[0]+old.bias[0],apply(V[-2],old),apply(prev[-2],raw)])
        p=np.stack(outputs,1);err=(p-target[:,None])**2;H.append(err.mean((0,2)).T)
        if train:
            sign=r.choice([-1,1],(128,8,2))
            raw.learn(V,target,sign);center.learn(Z,target,sign)
        else:
            loss=err[:,0].mean((1,2));j=loss.argmax()
            if loss[j]>worst:
                def sample(i):
                    msgs=[Z[-2][i,0],V[-2][i,0],np.zeros((8,4)),Z[-2][i,4]]
                    readers=[(center,0),(raw,0),(None,0),(center,4)]
                    if old is not None:
                        msgs.extend([V[-2][i,0],V[-2][i,0],prev[-2][i,0]])
                        readers.extend([(raw,0),(old,0),(raw,0)])
                    W=[o.W[a] if o else np.zeros((8,4,2)) for o,a in readers]
                    bias=[o.bias[a] if o else np.zeros((8,2)) for o,a in readers]
                    if old is not None:bias[4]=old.bias[0]
                    return dict(t=t,j=int(i),x=x[idx[i]],xc=xc[idx[i]],mean=means[idx[i]],msg=msgs,W=W,bias=bias,p=p[i],target=target[i])
                if not cases:cases.append(sample(24))
                cases[1:]=[sample(j)];worst=loss[j]
    return np.stack(H),cases
def run(k):
    Y=streams(k);scores=[];data=[];swap=[]
    for a in range(2):
        nets=[Net(k),Local(k)];train=[];test=[];cases=[];old=None
        for d in (a,1-a):
            train.append(play(nets,Y[d][0],k,d,True)[0])
            for h in ([a] if d==a else [a,1-a]):
                loss,samples=play(copy.deepcopy(nets),Y[h][1],k,h,False,old if h==a else None)
                test.append(loss[:,:,:4]);cases.append(samples)
                if loss.shape[-1]==7:swap.append(loss)
            if d==a:old=copy.deepcopy(nets[0])
        scores.append(np.concatenate(train+test));data.append(cases)
    H=np.stack(scores);cost=[]
    for d in range(2):
        for B in (H[d,512:536],H[d,536:560],H[1-d,560:],H[d,:32],H[1-d,256:288]):
            cost.extend([B.mean((0,1)),*B.mean(0)])
    cost=np.stack(cost)
    return dict(k=k,data=data,swap=swap,cost=cost,win=cost[:,0]<cost[:,2]),H
def stats(rows):
    idx=np.random.default_rng([683,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

