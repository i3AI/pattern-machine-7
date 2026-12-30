from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.spatial_v1 import Spatial,neighbors
from pm7.region_v1 import forecast
field=runpy.run_path(str(here.parent/'314/run.py'))['field']

def test(s,mode,bank,teacher):
    rng=np.random.default_rng([s,315,mode])
    d=1-2*(s%2);n=4096
    z=np.empty((n+1,48));z[0]=rng.normal(0,.5,48)
    labels=np.empty((n,48),int)
    redraw=rng.random(n)<(.025 if not mode else 1.)
    redraw[0]=True
    noise=rng.normal(0,.5*np.sqrt(1-.98**2),(n,48))
    for i in range(n):
        labels[i]=np.roll(np.repeat(rng.permutation(4),12),rng.integers(48)) if redraw[i] else np.roll(labels[i-1],d)
        x=z[i]
        z[i+1]=.98*np.choose(labels[i],[np.roll(x,1),np.roll(x,-1),x,-x])+noise[i]
    T=2048
    f,offset,prev,behavior=forecast(z,bank)
    if s==31500:
        check=z.copy();check[T+11:]*=-1
        alt=forecast(check,bank)
        assert np.allclose(f[:11],alt[0][:11]) and offset==alt[1]
    marked=(neighbors(z[T:-1])*teacher[labels[T:]]).sum(2)
    pred=np.concatenate((f,marked[:,None]),1)
    loss=((pred-z[T+1:,None])**2).transpose(0,2,1)
    changed=labels[T:]!=labels[T-1:-1]
    assert changed.any() and (~changed).any()
    examples=[]
    for i in [0,int(np.flatnonzero(redraw[T:])[0]),int(loss[:,:,0].mean(1).argmax())]:
        t=T+i
        examples.append(dict(tick=t+1,x=z[t],target=z[t+1],pred=pred[i],rule=labels[t],prior=labels[t-1],message=prev[i],upper=behavior[i],redraw=redraw[t]))
    return dict(offset=offset,full=loss.mean((0,1)),changed=loss[changed].mean(0),stable=loss[~changed].mean(0),redraw=loss[redraw[T:]].mean((0,1)),examples=examples)
def run(s):
    rng=np.random.default_rng(s)
    net=Spatial()
    z,l,_,_=field(rng,12,160)
    for x,y,r in zip(z,z[1:],l):net.learn(x,y,r[0])
    b=net.bank.maps()[:,:,0];teacher=net.teacher.maps()[:,:,0]
    mov,ind=[test(s,m,b,teacher) for m in range(2)]
    assert np.array_equal(b,net.bank.maps()[:,:,0])
    a=mov['full'];c=mov['changed'];u=ind['full']
    boundary=c[0]<=.8*min(c[2:6]);overall=a[0]<=.9*min(a[2:6]);safe=u[0]<=1.05*u[2]+.002
    return dict(seed=s,moving=mov,independent=ind,boundary=boundary,overall=overall,safe=safe,passes=boundary and overall and safe,shift=a[0]<=.9*a[6],slot=a[0]<=.9*a[1])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(31500,31520)],default=lambda x:x.tolist(),allow_nan=False))
