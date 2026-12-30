from pathlib import Path
import numpy as np,importlib.util,json
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('field',here.parent/'081/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def features(x,kind,w):
    z=x@w
    if kind=='center':return z[1:-4].reshape(-1,1)
    z=np.concatenate([np.roll(z,(i,j),(1,2)) for i in range(-1,2) for j in range(-1,2)],-1)
    a=z[1:-4] if kind=='around' else np.concatenate([z[1:-4],z[:-5]],-1)
    return a.reshape(-1,a.shape[-1])
def fit(a,b,c,seed):
    avg=a.mean(0);std=np.maximum(.001,a.std(0))
    w=np.random.default_rng(seed).normal(size=(a.shape[1],64))/np.sqrt(a.shape[1])
    def expand(x):
        h=(x-avg)/std
        return np.column_stack([h,np.tanh(h@w)])
    return ridge(expand(a),b,expand(c))
def ridge(x,y,z):
    a=x.mean(0);b=y.mean(0)
    w=np.linalg.solve((x-a).T@(x-a)+32*np.eye(len(a)),(x-a).T@(y-b))
    return (z-a)@w+b
def run(seed,world):
    rng=np.random.default_rng(seed)
    x=m.stream(rng,32,192,world);y=m.stream(rng,48,64,world)
    v,u,r=m.hierarchy(x,2,4)
    a=m.blocks(x[:128],4)
    g=a[:-4].reshape(-1,16).T@a[4:].reshape(-1,16)
    direct=np.linalg.eigh(g+g.T)[1][:,-4:]
    lower=lambda v:np.stack([np.kron(t.reshape(2,2),v.reshape(2,2)).ravel() for t in np.eye(4)],1)
    fixed=np.array([1,-1,-1,1])*.5 if world=='oppose' else np.ones(4)*.5
    a=m.blocks(x[128:],4);c=m.blocks(y,4)
    b=a[5:].reshape(-1,16);d=c[5:].reshape(-1,16)
    scale=np.sqrt(np.mean((b@r)**2));models={}
    for k,w in dict(center=r[:,None],around=r[:,None],history=r[:,None],lower=lower(v),fixed=lower(fixed),direct=direct,raw=np.eye(16)).items():
        p=fit(features(a,k,w),np.column_stack([b,(b@r)/scale]),features(c,k,w),seed+5000)
        q=p[:,:16].clip(-1,1)
        models[k]=dict(skill=1-((q-d)**2).mean(),accuracy=((q>=0)==(d>0)).mean(),
            closure=((p[:,16]-d@r/scale)**2).mean(),outputs=q[:144].round(4).tolist(),
            scalar=p[:144,16].round(4).tolist(),weights=r.tolist() if k in ['center','around','history'] else [])
    return dict(models=models,inputs=c[1].reshape(-1,16).astype(int).tolist(),past=c[0].reshape(-1,16).astype(int).tolist(),
        targets=d[:144].astype(int).tolist(),truth=(d[:144]@r/scale).round(4).tolist())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,**{w:run(i,w) for w in ['agree','oppose','null']}) for i in range(1600,1620)]))
