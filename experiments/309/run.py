import numpy as np,sys,json,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.bank_v1 import Bank
from pm7.replay_v1 import Decoder,tasks
rules=runpy.run_path(str(here.parent/'308/run.py'))['rules']
def train(seed):
    rng=np.random.default_rng(seed)
    w=rules(rng)
    bank=Bank('grow');counts=np.zeros((8,4),int)
    for pair in [[0,1],[2,3]]:
        for _ in range(80):
            for a in rng.permutation(pair):
                x=rng.uniform(-1,1,(16,6))
                y=x@w[a]+rng.normal(0,.03,x.shape)
                counts[bank.learn(x,y),a]+=1
    assert (counts.sum(0)==80).all()
    return bank,counts,w,rng

def run(seed):
    bank,counts,w,rng=train(seed)
    before=bank.maps()
    decoder=Decoder(bank,np.random.default_rng([seed,309]))
    x,y,p=tasks(w,rng)
    assert np.array_equal(before,bank.maps())
    routes,pred=decoder.predict(x[:,:4],y[:,:4],x[:,4])
    assert np.array_equal(pred[:10],decoder.predict(x[:10,:4],y[:10,:4],x[:10,4])[1])
    labels=counts.argmax(1)
    aligned=labels[routes]
    valid=bank.size==4 and len(set(labels[:bank.size]))==4
    exact=(aligned==p[:,None]).all(2)&valid
    loss=((pred-y[:,4,None])**2).mean(2)
    cross=p[:,0]//2!=p[:,1]//2
    row=dict(seed=seed,counts=counts,examples=[])
    passed=np.ones(4,bool)
    for name,m in [('cross',cross),('within',~cross)]:
        assert m.sum()==1024
        e=loss[m].mean(0);a=exact[m].mean(0)
        passed[:3]&=(a[:3]>=.9)&(e[:3]<=.025)&(e[:3]<=.25*e[4])
        passed[3]&=a[3]>=.95 and e[3]<=.005
        row[name]=dict(error=e,accuracy=a,disagree=(routes[m]!=routes[m,3:4]).any(2).mean(0))
        for i in [np.flatnonzero(m)[0],np.where(m,loss[:,0],-1).argmax(),np.where(m,loss[:,1],-1).argmax()]:
            assert np.allclose(pred[i,:4],np.stack([x[i,4]@before[l]@before[r] for l,r in routes[i]]))
            row['examples'].append(dict(x=x[i],y=y[i],path=p[i],pred=pred[i],choices=aligned[i]))
    row['passes']=dict(zip(decoder.names,passed))
    return row
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(30900,30920)],default=lambda x:x.tolist(),allow_nan=False))
