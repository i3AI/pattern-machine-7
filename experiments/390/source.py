import sys,json,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Unit
from pm7.live_v1 import Ridge

def world(seed):
    rng=np.random.default_rng(seed);n=16384
    def ar(d,r):
        a=rng.normal(size=(n,d))
        for i in range(1,n):a[i]=r*a[i-1]+np.sqrt(1-r*r)*a[i]
        return a
    dial=np.tanh(ar(1,.985))
    source=.35*ar(4,.55)
    vel=np.column_stack([source,dial*(source@np.linalg.qr(rng.normal(size=(4,4)))[0])+rng.normal(0,.03,(n,4))])
    phase=np.vstack([rng.uniform(-np.pi,np.pi,(1,8)),vel]).cumsum(0)
    gain=np.ones_like(phase)
    phase[12289:]+=rng.uniform(-np.pi,np.pi,8)
    gain[12289:]=rng.uniform(.65,1.35,8)
    frames=gain[:,:,None]*np.stack([np.cos(phase),np.sin(phase)],2)+rng.normal(0,.025,(n+1,8,2))
    command=rng.normal(size=n);target=command*dial[:,0]+rng.normal(0,.05,n)
    return frames,vel,dial[:,0],command,target

def run(seed):
    frames,vel,dial,cmd,target=world(seed)
    lower=[Unit(2,2,1) for _ in range(8)]
    upper=[Unit(k,k,1) for k in [4,4,4,4,8]]
    readers=[Ridge(2) for _ in range(5)]+[Ridge(1),Ridge(2)]
    tail=np.zeros((7,5));examples=[];logs=[];states=[]
    for b in range(256):
        i=slice(64*b,64*b+64)
        before=frames[:-1][i];now=frames[1:][i]
        parts=[u.observe(before[:,j],now[:,j]) for j,u in enumerate(lower)]
        z=np.column_stack([x[0] for x in parts])
        area=before[:,:,0]*now[:,:,1]-before[:,:,1]*now[:,:,0]
        data=[z,vel[i],area,now[:,:,0],now.reshape(64,-1)]
        layers=[u.observe(*np.split(a,2,axis=1)) for a,u in zip(data,upper)]
        g=np.vstack([tail,np.column_stack([x[0] for x in layers])])
        tail=g[-7:].copy()
        msg=np.lib.stride_tricks.sliding_window_view(g,8,axis=0).mean(-1)
        codes=[*msg.T,None,dial[i]]
        design=[cmd[i,None] if a is None else np.column_stack([cmd[i],cmd[i]*a]) for a in codes]
        pred=np.column_stack([x@r.w for x,r in zip(design,readers)])
        if 128<=b<160:
            for x,r in zip(design,readers):r.update(x,target[i])
        if b>=160:
            logs.append(np.column_stack([cmd[i],target[i],dial[i],pred]))
            states.append(np.column_stack([z,vel[i],area,msg]))
            if b in [160,191,192,220,255]:
                for k in [0,int(np.argmax((pred[:,0]-target[i])**2))]:
                    examples.append(dict(t=int(i.start+k),before=before[k],now=now[k],localpred=[x[3][k] for x in parts],inputs=[a[k] for a in data],upperpred=[x[3][k] for x in layers],codes=[v[k] if v is not None else None for v in codes],cmd=cmd[i][k],truth=target[i][k],pred=pred[k]))
    logs=np.vstack(logs);states=np.vstack(states)
    err=(logs[:,3:]-logs[:,1:2])**2
    score=np.array([err[:2048].mean(0),err[2048:].mean(0)])
    corr=[]
    for sl in [slice(0,2048),slice(2048,None)]:
        c=np.corrcoef(np.column_stack([states[sl],logs[sl,2]]).T)**2
        corr.append([np.diag(c[:8,8:16]),np.diag(c[16:24,8:16]),c[24:29,-1]])
    a,v=score
    gates=[v[0]<=.75*v[3],v[0]<=.75*v[5],v[0]<=1.5*v[1]+.01,v[0]<=1.5*a[0]+.01]
    return dict(seed=seed,score=score,examples=examples,log=logs,corr=corr,gates=gates,passes=bool(all(gates)),beats=bool(v[0]<=.85*min(v[2],v[4])),known=bool(v[1]<=.75*v[5]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38900,38920)],default=lambda x:x.tolist(),allow_nan=False))
