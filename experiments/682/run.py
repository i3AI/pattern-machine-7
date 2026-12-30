from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r682.unit import Net
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    n=256*136;j=((n+13)//14)*14
    return [(bits[:n],bits[n:]),(img[:n],img[j:j+24*136])]
def play(net,y,k,d,train):
    net.clear()
    x=np.lib.stride_tricks.sliding_window_view(np.pad(y,((7,0),(0,0))),8,axis=0)
    r=np.random.default_rng([682,k,2,d]);H=[];cases=[];worst=-1
    for t in range(len(y)//136):
        start=136*t;idx=start+np.arange(128)
        target=np.stack([y[idx+1],y[idx+4]],2)
        V=net.issue(x[start:start+136])
        p=np.concatenate([V[-1][:128],np.repeat(y[idx,None,:,None],2,3)],1)
        err=(p-target[:,None])**2
        H.append(err.mean((0,2)).T)
        if train:net.learn(V,target,r.choice([-1,1],(128,8,2)))
        else:
            loss=err[:,0].mean((1,2));j=loss.argmax()
            if loss[j]>worst:
                def sample(i):
                    return dict(t=t,j=int(i),x=x[idx[i]],msg=V[-2][i],W=net.W,bias=net.bias,p=p[i],target=target[i])
                if not cases:cases.append(sample(24))
                cases[1:]=[sample(j)];worst=loss[j]
    return np.stack(H),cases
def run(k):
    Y=streams(k);scores=[];data=[]
    for a in range(2):
        net=Net(k);train=[];test=[];cases=[]
        for d in (a,1-a):
            train.append(play(net,Y[d][0],k,d,True)[0])
            for h in ([a] if d==a else [a,1-a]):
                loss,samples=play(copy.deepcopy(net),Y[h][1],k,h,False)
                test.append(loss);cases.append(samples)
        scores.append(np.concatenate(train+test));data.append(cases)
    H=np.stack(scores);cost=[]
    for d in range(2):
        for B in (H[d,512:536],H[d,536:560],H[1-d,560:],H[d,:32],H[1-d,256:288]):
            cost.extend([B.mean((0,1)),*B.mean(0)])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,4]),H
def stats(rows):
    idx=np.random.default_rng([682,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

