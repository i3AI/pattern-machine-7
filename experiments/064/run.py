from pathlib import Path
import json,importlib.util,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'063/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def world(seed,level):
    rng=np.random.default_rng(seed)
    N=6144
    d=rng.permutation(48)//4
    fam=rng.permutation(12)//4
    busy=((rng.random((N,3))<.08).cumsum(0)+rng.integers(2,size=3))%2
    pulse=rng.random((N,12))<np.where(busy[:,fam],.60,.04)
    init=rng.integers(2,size=12)
    state=np.vstack([init,pulse])
    if not level:state=state.cumsum(0)%2
    sensors=state[:,d]^(rng.random((N+1,48))<.20)
    avg=sensors@m.pool(d)
    vote=np.where(avg==.5,sensors[:,np.unique(d,return_index=True)[1]],avg>.5).astype(int)
    x=vote[1:-1];y=vote[2:];Y=state[2:]
    pair=2*vote[:-2]+x
    tr=slice(0,4095);val=slice(4095,5119);test=slice(5119,None)
    assert len(y[test])==len(y[val])==1024 and np.array_equal(y[test],vote[5121:])
    def weights(c):
        W=(c[:,None]==c).astype(float)-np.eye(12)
        return W/np.maximum(W.sum(0),1)
    def fit(F,ridge=0):
        pred=np.zeros_like(x,float)
        for b in [0,1]:
            mask=x[tr]==b
            U=F[tr][mask];v=y[tr][mask]
            A=U-U.mean(0)
            w=np.linalg.lstsq(A,v-v.mean(),rcond=None)[0] if ridge==0 else np.linalg.solve(A.T@A+ridge*np.eye(A.shape[1]),A.T@(v-v.mean()))
            pred[x==b]=v.mean()+(F[x==b]-U.mean(0))@w
        return pred.clip(0,1)
    def stat(z):
        return dict(validation=((z[val]-y[val])**2).mean(),error=((z[test]-Y[test])**2).mean(),
            noisy=((z[test]-y[test])**2).mean(),samples=z[test][:4].round(5).tolist())
    hist=np.eye(4)[pair]
    results=dict(own=stat(fit(np.zeros_like(x[:,:,None]))),
        full=stat(fit(np.einsum('tif,ij->tjf',hist,weights(fam)),10)))
    pred=np.zeros_like(x,float)
    for j in range(12):
        F=hist[:,np.arange(12)!=j].reshape(len(x),44)
        for b in [0,1]:
            mask=x[tr,j]==b
            U=F[tr][mask];v=y[tr,j][mask];A=U-U.mean(0)
            w=np.linalg.solve(A.T@A+10*np.eye(44),A.T@(v-v.mean()))
            pred[x[:,j]==b,j]=v.mean()+(F[x[:,j]==b]-U.mean(0))@w
    results['ridge']=stat(pred.clip(0,1))
    menus={k:[] for k in ['learned','pooled','given']}
    for bit in range(1,8):
        e=np.array([0,bit&1,(bit>>1)&1,bit>>2])[pair]
        c=m.partition(e[tr])
        for k,g in zip(menus,[c,fam*0,fam]):
            z=fit((e@weights(g))[:,:,None])
            menus[k].append(dict(**stat(z),bit=bit,map=g.tolist(),exact=m.m.same(g,fam)))
    for k,v in menus.items():results[k]=min(v,key=lambda q:q['validation'])
    results['change']=menus['learned'][2];results['current']=menus['learned'][4]
    return dict(models=results,menus=menus,family=fam.tolist(),input=pair[test][:4].tolist(),actual=Y[test][:4].tolist(),vote=y[test][:4].tolist())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,change=world(i,False),level=world(i,True)) for i in range(1240,1260)]))
