import sys,json,runpy,numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.restore_v1 import origins,delays
from pm7.retrieve_v1 import Memory
base=runpy.run_path(str(here.parent/'343/run.py'))

def run(seed):
    _,now,y=base['data'](seed)
    a=base['phase']['data'](seed)[0]
    b=now[:,:,4:].transpose(1,0,2).reshape(-1,8)
    memory=Memory(seed)
    log=[];examples=[];errors=np.zeros((3,2,6,2));counts=np.zeros((3,2))
    for visit in range(4):
        domain=(seed+visit)%2
        start,end=(0,24) if visit<2 else (24,32)
        for i in range(start,end):
            sl=slice(256*i,256*(i+1))
            x=(a,b)[domain][sl];meter=y[sl,domain*2:domain*2+2]
            t=len(log)
            choices=memory.choices(x[:64])
            choices.append(sorted([j for j,b0 in enumerate(memory.blocks) if log[b0[0]][0]==domain],key=lambda j:memory.blocks[j][0])[-16:])
            results=[memory.replay(c,x,j==0) for j,c in enumerate(choices)]
            ids=[z[0] for z in results]
            assert all(all(i0<t for i0 in sel) for sel in ids)
            log.append([domain,ids])
            preds=np.concatenate([z[1] for z in results],1)
            h=results[0][2]
            truth=meter[origins[:,None]+delays]
            loss=((preds-truth[:,None])**2).sum(-1)
            stage=0 if 20<=i<24 else 1 if i==24 else 2 if i>=28 else None
            if stage is not None:
                errors[stage,domain]+=loss.mean(0)
                counts[stage,domain]+=1
                if stage==1:
                    for j in (0,loss[:,0].mean(1).argmax()):
                        o=origins[j]
                        examples.append(dict(domain=domain,block=len(log),offset=o,prefix=x[:64],history=x[o-7:o+1],high=h[j],pred=preds[j],truth=truth[j],loss=loss[j]))
            memory.add(t,x,meter)
    assert np.array_equal(counts,[[4,4],[1,1],[4,4]])
    errors/=counts[:,:,None,None]
    r,w,h,s,c,k=errors[1].mean(2).T
    baseline=errors[0].mean(2)
    gates=np.array([[a<=1.1*k+.005,a<=1.25*baseline[:,j]+.005,a<=.8*c] for j,a in [(0,r),(3,s)]])
    return dict(seed=seed,log=log,examples=examples,error=errors,gates=gates,passes=bool(gates[0].all()),static=bool(gates[1].all()),protect=gates[:,:2].all((1,2)),known=k<=1.25*baseline[:,5]+.005,win=bool(r.mean()<=.9*s.mean()),dual=bool(r[0]<=.8*w[0] and r[1]<=.8*h[1] and r[0]<=1.1*h[0]+.005 and r[1]<=1.1*w[1]+.005))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34600,34620)],default=lambda x:x.tolist(),allow_nan=False))
