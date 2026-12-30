import numpy as np,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'043/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P[:3]
def move(z,d,a):
    return np.roll(z,d,axis=-1)^(z&np.roll(z,-d,axis=-1))^a
def world(seed,active):
    rng=np.random.default_rng(seed)
    g,h=map(int,rng.permutation(3)[:2])
    enc=np.argsort(2*P[g]+P[h])
    d,e=rng.choice([-1,1],2)
    z,u=rng.integers(2,size=(2,32))
    freq=[np.full((3,n,2),.5) for n in [8,16]]
    row=np.arange(3)[:,None]
    history=[]
    ac=np.zeros((3,2,2))
    for a in rng.integers(2,size=128)*active:
        x=enc[2*z+u]
        z,u=move(z,d,a),move(u,e,0)
        y=enc[2*z+u]
        v=P[:,x]
        key=4*np.roll(v,1,axis=1)+2*v+np.roll(v,-1,axis=1)
        losses=[]
        for F,K in zip(freq,[key,key+8*a]):
            c=F[row,K]
            q=c[:,:,1]/c.sum(2)
            losses.append(((q-P[:,y])**2).mean(1))
            np.add.at(F,(row,K,P[:,y]),1)
        history.append(losses)
        np.add.at(ac,(row,a,P[:,y]),1)
    blind,aware=np.mean(history[-64:],0)
    gain=blind-aware
    marginal=abs(np.diff(ac[:,:,1]/np.maximum(ac.sum(2),1),axis=1)).ravel() if active else np.zeros(3)
    choices=dict(gain=[gain.argmax()],predict=[aware.argmin()],marginal=[marginal.argmax()],two=np.argsort(aware)[:2])
    c=rng.integers(4,size=64)
    A,B=rng.integers(2,size=(2,1024,32))
    initial=enc[2*A+B]
    r=np.arange(1024)
    loc=rng.integers(32,size=1024)
    goal=rng.integers(2,size=1024)
    target=np.stack([move(move(A,d,0),d,a)[r,loc] for a in [0,1]],1)
    other=move(move(B,e,0),e,0)[r,loc]
    assert np.all(target[:,0]!=target[:,1])
    out=dict(actual=g,other=h,loss=aware.tolist(),blind=blind.tolist(),gain=gain.tolist(),marginal=marginal.tolist(),
        inputs=initial[:6].tolist(),loc=loc[:6].tolist(),goal=goal[:6].tolist(),targets=target[:6].tolist(),passive=other[:6].tolist(),models={})
    table=freq[1].argmax(2)
    for name,js in choices.items():
        maps=P[js]
        weight=2**np.arange(len(js))
        def combine(v):return np.tensordot(weight,v,axes=(0,0))
        read=np.zeros((2,2**len(js),2))
        for j,idx in enumerate([g,h]):np.add.at(read[j],(combine(maps[:,c]),P[idx,c]),1)
        read=read.argmax(2)
        forecasts=[]
        for a in [0,1]:
            code=maps[:,initial]
            for b in [0,a]:
                ids=4*np.roll(code,1,axis=2)+2*code+np.roll(code,-1,axis=2)+8*b
                code=table[np.asarray(js)[:,None,None],ids]
            forecasts.append(read[:,combine(code[:,r,loc])])
        f,o=np.stack(forecasts,2)
        choice=((f[:,0]!=goal)&(f[:,1]==goal)).astype(int)
        out['models'][name]=dict(select=list(map(int,js)),read=read.tolist(),success=(target[r,choice]==goal).mean(),
            controlled=(f==target).mean(),other=(o==other[:,None]).mean(),forecast=f[:6].tolist(),independent=o[:6].tolist(),choice=choice[:6].tolist())
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,active=world(i,True),passive=world(i,False)) for i in range(1060,1080)]))
