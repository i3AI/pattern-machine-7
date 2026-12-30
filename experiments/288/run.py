from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'286/run.py'))
def intern(z):return np.unique(z,axis=0,return_inverse=True)[1]
def hierarchy(sensor,M):
    codes=[sensor];raw=sensor[:,None]
    for _ in range(2):
        g=intern(np.column_stack((sensor,codes[-1][M])))
        raw=np.column_stack((sensor,raw[M].reshape(256,-1)))
        f=intern(raw)
        assert np.array_equal(g[:,None]==g,f[:,None]==f)
        codes.append(g)
    return codes,raw,f
def run(seed,mode):
    rng=np.random.default_rng(seed);perm=rng.permutation(4)
    X=np.arange(256);M=np.array([[base['physical'](np.array([j]),i,mode,perm)[1] for j in range(4)] for i in X])
    inv=np.argsort(perm)[perm^1]
    assert np.all(M[M,inv]==X[:,None])
    tile=rng.integers(2,size=16);old=tile[(X//16%4)*4+X%4];new=rng.integers(2,size=256)
    u,_,_=hierarchy(old,M);g,raw,f=hierarchy(old*2+new,M)
    assert np.all((g[2][:,None]!=g[2])|(u[2][:,None]==u[2]))
    goal=X
    for _ in range(5):goal=M[goal,0]
    assert np.all(goal[:,None,None]!=M[M])
    y=new[goal];train=rng.integers(256,size=1024);test=rng.integers(256,size=2048)
    models={};cost=np.array([0,8,40])
    for k,code,depth in [('old',u[2],2),('now',g[0],0),('one',g[1],1),('two',g[2],2),('flat',f,2),('place',X,0),('split',None,0)]:
        memory={};flags=set();work=0
        def visit(x):
            if k!='split':return (depth,code[x])
            j=0
            while (j,g[j][x]) in flags:j+=1
            return (j,g[j][x])
        for x in train:
            key=visit(x);work+=cost[key[0]]
            row=memory.setdefault(key,[0,0]);row[y[x]]+=1
            if k=='split' and key[0]<2 and min(row)>0:flags.add(key)
        keys=[visit(x) for x in X];d=np.array([key[0] for key in keys])
        ids=intern(np.array(keys));a=np.bincount(ids);b=np.bincount(ids,weights=y)
        ideal=(b/a)[ids]
        cnt=np.array([memory.get(key,[0,0]) for key in keys]);n=cnt.sum(1)
        p=np.where(n>0,cnt[:,1]/np.maximum(n,1),.5)
        models[k]=dict(loss=((p[test]-y[test])**2).mean(),risk=((ideal-y)**2).mean(),unseen=(n[test]==0).mean(),trainCost=work,probes=cost[d[test]].mean(),groups=len(a),stored=len(memory),pred=p[test[:8]],depth=d[test[:8]],flags=len(flags),counts=cnt[test[:8]])
    assert np.array_equal(models['two']['pred'],models['flat']['pred']) and models['two']['loss']==models['flat']['loss']
    L=models['two']['loss']
    return dict(models=models,obs=raw[test[:8]],target=y[test[:8]],inverse=inv,win=all(models[k]['loss']-L>=.03 for k in ['old','one']) and L<=models['place']['loss']+.02,save=models['split']['loss']<=L+.02 and models['split']['probes']<=30)
if __name__=='__main__':
    rows=[dict(seed=i,ordinary=run(i,0),flip=run(i,2),both=run(i,3)) for i in range(28800,28820)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
