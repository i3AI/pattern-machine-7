from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r684.unit import Net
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
    r=np.random.default_rng([682,k,2,d]);H=[];Q=[];cases=[];worst=-1
    for t,block in enumerate(y.reshape(-1,136,8)):
        V=net.issue(block,d);x,h,der,v,out,pred,p,mix=V
        target=np.stack([block[1:129],block[4:132]],2)
        err=(p-target[:,None])**2
        H.append(err.mean((0,2)).T);Q.append(mix[:,0])
        if not train:
            loss=err[:,0].mean((1,2));j=loss.argmax()
            if loss[j]>worst:
                def sample(i):
                    return dict(t=t,j=int(i),x=x[i],msg=out[i],W=net.W,bias=net.bias,mix=mix,pred=pred[i],p=p[i],target=target[i])
                if not cases:cases.append(sample(24))
                cases[1:]=[sample(j)];worst=loss[j]
        net.observe(V,block,r.choice([-1,1],(128,8,2)),train)
    return np.stack(H),cases,np.stack(Q)
def run(k):
    Y=streams(k);scores=[];data=[];choices=[]
    for a in range(2):
        net=Net(k);train=[];test=[];cases=[];tr=[];te=[]
        for d in (a,1-a):
            loss,_,q=play(net,Y[d][0],k,d,True);train.append(loss);tr.append(q)
            for h in ([a] if d==a else [a,1-a]):
                loss,samples,q=play(copy.deepcopy(net),Y[h][1],k,h,False)
                test.append(loss);cases.append(samples);te.append(q)
        choices.append(np.concatenate(tr+te))
        scores.append(np.concatenate(train+test));data.append(cases)
    H=np.stack(scores);cost=[]
    for d in range(2):
        for B in (H[d,512:536],H[d,536:560],H[1-d,560:],H[d,536:540],H[1-d,256:288]):
            cost.extend([B.mean((0,1)),*B.mean(0)])
    cost=np.stack(cost)
    return dict(k=k,data=data,choices=choices,cost=cost,win=cost[:,0]<cost[:,3]),H
def stats(rows):
    idx=np.random.default_rng([684,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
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

