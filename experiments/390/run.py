from source import world,Unit,Ridge,np,sys,json,Path
from pm7.consolidate_v1 import encode,rebuild
here=Path(__file__).resolve().parent
def run(seed):
    frames,vel,dial,cmd,target=world(seed)
    lower=[Unit(2,2,1) for _ in range(8)]
    upper=[Unit(4,4,1) for _ in range(5)]
    readers=[Ridge(2) for _ in range(5)]+[Ridge(1)]
    tail=np.zeros((7,5));examples=[];logs=[];stored=[];checks=[]
    for b in range(256):
        first=64*b
        if b>=64 and b%32==0:
            raw=encode(frames[first-4096:first+1],lower)
            old=np.vstack(stored)
            assert len(old)==len(raw)==4096
            checks.append([first-4096,first-1,np.mean((raw-old)**2)])
            upper[0]=rebuild(raw,upper[0]);upper[1]=rebuild(old,upper[1])
        i=slice(first,first+64)
        before=frames[:-1][i];now=frames[1:][i]
        parts=[u.observe(before[:,j],now[:,j]) for j,u in enumerate(lower)]
        z=np.column_stack([x[0] for x in parts])
        stored=(stored+[z])[-64:]
        area=before[:,:,0]*now[:,:,1]-before[:,:,1]*now[:,:,0]
        data=[z,z,z,area,vel[i]]
        layers=[u.observe(a[:,:4],a[:,4:]) for a,u in zip(data,upper)]
        g=np.vstack([tail,np.column_stack([x[0] for x in layers])])
        tail=g[-7:].copy()
        msg=np.lib.stride_tricks.sliding_window_view(g,8,axis=0).mean(-1)
        design=[np.column_stack([cmd[i],cmd[i]*a]) for a in msg.T]+[cmd[i,None]]
        pred=np.column_stack([x@r.w for x,r in zip(design,readers)])
        if 128<=b<160:
            for x,r in zip(design,readers):r.update(x,target[i])
        if b==159:fixed=[r.w.copy() for r in readers]
        if b>=160:
            logs.append(np.column_stack([cmd[i],target[i],dial[i],pred,msg]))
            if b in [160,191,192,220,224,255]:
                for k in [0,int(np.argmax((pred[:,0]-target[i])**2))]:
                    examples.append(dict(t=int(first+k),before=before[k],now=now[k],localpred=[x[3][k] for x in parts],inputs=[a[k] for a in data],upperpred=[x[3][k] for x in layers],codes=[*msg[k],None],cmd=cmd[i][k],truth=target[i][k],pred=pred[k]))
    assert all(np.array_equal(w,r.w) for w,r in zip(fixed,readers))
    logs=np.vstack(logs)
    err=(logs[:,3:9]-logs[:,1:2])**2
    score=np.array([err[:2048].mean(0),err[2048:].mean(0)])
    a,v=score
    gates=[v[0]<=.80*v[2],v[0]<=.85*v[1],v[0]<=1.5*v[3]+.01,v[0]<=1.5*a[0]+.01]
    return dict(seed=seed,score=score,examples=examples,log=logs,weights=fixed,checks=checks,gates=gates,passes=bool(all(gates)),stored=bool(v[1]<=min(.8*v[2],1.5*v[3]+.01,1.5*a[1]+.01)))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(39000,39020)],default=lambda x:x.tolist(),allow_nan=False))
