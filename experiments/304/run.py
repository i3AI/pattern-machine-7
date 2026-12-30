from pathlib import Path
import numpy as np,sys,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.loop_v1 import Loop
def stream(s,m):
    rng=np.random.default_rng([s,m])
    d=rng.integers(2,size=600) if m else ((np.arange(600)+rng.integers(4))%4)//2
    x=np.zeros((600,8));x[:400]=rng.uniform(-.8,.8,(400,8))
    for a in x[400:]:a[rng.choice(8,2,replace=False)]=[.8,-.8]
    assert (np.count_nonzero(x,axis=1)==np.repeat([8,2],[400,200])).all()
    ix=(np.arange(8)-np.arange(24)[None,:,None]*(1-2*d[:,None,None]))%8
    z=x[np.arange(600)[:,None,None],ix]
    return (z+rng.normal(0,.03,z.shape)).clip(-1,1),d
def run():
    seeds=np.repeat(np.arange(30400,30420),2)
    z,d=map(np.stack,zip(*(stream(s,i%2) for i,s in enumerate(seeds))))
    net=Loop(seeds)
    loss=np.zeros((600,23,40,5));slots=np.zeros((600,40,5),int)
    examples=[[] for _ in seeds]
    for i in range(600):
        prior=net.prior.copy()
        net.start(z[:,i,0])
        assert np.array_equal(prior,net.bottom.prob.reshape(40,5,2)) and (prior[:,1]==.5).all()
        for t in range(1,24):
            pred=net.predict()
            target=z[:,i,t]
            loss[i,t-1]=((pred-target[:,None])**2).mean(-1)
            if t==1 and i in (399,400,401,500):
                parts=net.bottom.predict().reshape(40,5,2,8)
                assert np.allclose(pred,(prior[:,:,:,None]*parts).sum(2))
                for j in range(40):
                    examples[j].append(dict(segment=i+1,input=z[j,i,0],prior=prior[j],parts=parts[j],pred=pred[j],target=target[j],direction=d[j,i]))
            net.learn(target,d[:,i])
        slots[i]=net.finish(target,d[:,i]).argmax(-1)
    rows=[]
    for j,s in enumerate(seeds):
        if j%2==0:rows.append(dict(seed=s))
        match=slots[:,j]==d[j,:,None]
        flip=match[300:400].mean(0)<.5
        first=loss[400:,0,j].mean(0);later=loss[400:,1:,j].mean((0,1))
        rows[-1][['structured','independent'][j%2]]=dict(first=first,later=later,dense=loss[300:400,0,j].mean(0),early=loss[400:420,0,j].mean(0),agreement=(match[400:]!=flip).mean(0),flip=flip,examples=examples[j],passes=first[0]<=.7*first[1:4].min() and later[0]<=1.1*later[1],label=first[4]<=.7*first[1])
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
