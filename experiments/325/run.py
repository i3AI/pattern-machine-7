import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.panel_v1 import Panel

def world(seed,w):
    g=np.random.default_rng([seed,w])
    maps=[]
    while len(maps)<4:
        if w:
            q,r=np.linalg.qr(g.normal(size=(4,4)))
            m=q*np.sign(np.diag(r))
        else:m=g.permutation(np.eye(4))*g.choice([-1,1],4)
        if not any(np.array_equal(m,a) for a in maps):maps.append(m)
    cycle=g.permutation(4)
    names=np.array([g.permutation(8),8+g.permutation(8)]).reshape(2,4,2)
    state=g.integers(4)
    ids=[state]
    for _ in range(768):
        state=(state+1)%4 if g.random()<.85 else g.integers(4)
        ids.append(state)
    dev=cycle[ids]
    t=np.arange(768)
    name=names[((t>=384)&(t<576)).astype(int),dev[:-1],g.integers(2,size=768)]
    true=np.array(maps)[dev]
    x=np.eye(4)[g.integers(4,size=(768,3))]
    y=x@true[:-1]+g.normal(0,.04,size=x.shape)
    u=g.normal(size=(768,4))
    return name,x,y,true,u/np.linalg.norm(u,axis=1,keepdims=True)

def process(name,x,y,true,check):
    n,T=name.shape
    net=Panel(n)
    allmaps=[]
    for t in range(T):
        out=net.step(name[:,t],x[:,t],y[:,t],true[:,t],t in (384,576))
        if check and t in (0,383,415,600):
            for i in range(n):
                mask=name[i,:t+1]==name[i,t]
                a=x[i,:t+1][mask].reshape(-1,4)
                b=y[i,:t+1][mask].reshape(-1,4)
                assert np.allclose(np.linalg.solve(np.eye(4)+a.T@a,a.T@b).clip(-1,1),out[i,-1])
        allmaps.append(out)
    return np.stack(allmaps,1)
def run(w):
    name,x,y,true,u=map(np.stack,zip(*(world(seed,w) for seed in range(32500,32520))))
    maps=process(name,x,y,true,True)
    changed=y[:,:405].copy()
    changed[:,401:]*=-1
    assert np.array_equal(maps[:,:401],process(name[:,:405],x,changed,true,False)[:,:401])
    assert np.array_equal(maps[:,:384,0],maps[:,:384,5])
    pred=np.einsum('nti,ntmij->ntmj',u,maps)
    actual=np.einsum('nti,ntij->ntj',u,true[:,1:])
    loss=((pred-actual[:,:,None])**2).mean(3)
    results=[]
    for i in range(len(name)):
        def sample(t):
            return dict(t=int(t),name=int(name[i,t]),x=x[i,t].tolist(),y=y[i,t].tolist(),panel=maps[i,t,-1].tolist(),true=true[i,t].tolist(),query=u[i,t].tolist(),pred=pred[i,t].tolist(),actual=actual[i,t].tolist(),error=loss[i,t].tolist())
        stats=[];examples=[]
        for a,b in [(288,384),(384,432),(480,576),(576,624)]:
            z=loss[i,a:b]
            stats.append(z.mean(0))
            examples.extend(sample(a+j) for j in [0,z[:,0].argmax(),(z[:,2]-z[:,0]).argmax()])
        old,early,late,back=stats
        new=(early+late)/2
        def passed(j):
            return bool(new[j]<=.85*new[[2,3,6]].min() and early[j]<=.9*early[5] and back[j]<=old[j]+.04)
        results.append(dict(windows=np.array(stats).tolist(),examples=examples,recursive=passed(0),grounded=passed(1),advantage=bool(new[0]<=.90*new[1])))
    return results

if __name__=='__main__':
    data=[dict(seed=32500+i,routing=a,mixing=b) for i,(a,b) in enumerate(zip(run(0),run(1)))]
    (here/'results.json').write_text(json.dumps(data))
