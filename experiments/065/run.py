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
    tr=slice(0,4095);val=slice(4095,5119);test=slice(5119,None)
    y=sensors[2:];Y=state[2:,d]
    def stat(z):
        return dict(validation=((z[val]-y[val])**2).mean(),error=((z[test]-Y[test])**2).mean(),
            noisy=((z[test]-y[test])**2).mean(),samples=z[test][:3].round(5).tolist())
    results={}
    F=sensors[:4097]
    for name,c in dict(repeat=m.partition(F),corr=m.m.group(F-F.mean(0),.25),given=d,raw=np.arange(48)).items():
        avg=sensors@m.pool(c)
        vote=np.where(avg==.5,sensors[:,np.unique(c,return_index=True)[1]],avg>.5).astype(int)
        x=vote[1:-1];pair=2*vote[:-2]+x
        if name=='raw':
            hist=np.eye(4)[pair].reshape(len(x),-1)
            z=np.zeros_like(x,float)
            for j in range(48):
                for b in [0,1]:
                    mask=x[tr,j]==b
                    U=hist[tr][mask];v=y[tr,j][mask];A=U-U.mean(0)
                    w=np.linalg.solve(A.T@A+10*np.eye(A.shape[1]),A.T@(v-v.mean()))
                    z[x[:,j]==b,j]=v.mean()+(hist[x[:,j]==b]-U.mean(0))@w
            results['ridge']=stat(z.clip(0,1))
        def fit(features,ridge=0):
            pred=np.zeros_like(x,float)
            for b in [0,1]:
                mask=x[tr]==b
                U=features[tr][mask];v=avg[2:][tr][mask]
                count=np.broadcast_to(np.bincount(c),x[tr].shape)[mask]
                if not len(U):continue
                a=np.average(U,0,weights=count);mu=np.average(v,weights=count)
                A=U-a
                cov=A.T@(A*count[:,None]);rhs=A.T@((v-mu)*count)
                w=np.linalg.solve(cov+ridge*np.eye(len(a)),rhs) if ridge else rhs/max(cov[0,0],1e-10)
                pred[x==b]=mu+(features[x==b]-a)@w
            return stat(pred[:,c].clip(0,1))
        def weights(g):
            W=(g[:,None]==g).astype(float)-np.eye(len(g))
            return W/np.maximum(W.sum(0),1)
        menu=[]
        for bit in range(1,8):
            e=np.array([0,bit&1,(bit>>1)&1,bit>>2])[pair]
            g=m.partition(e[tr])
            menu.append(dict(**fit((e@weights(g))[:,:,None]),bit=bit,groups=g.tolist()))
        best=min(menu,key=lambda r:r['validation'])
        g=np.array(best['groups'])
        info=dict(lower=c.tolist(),upper=g[c].tolist(),switches=m.m.same(c,d),families=m.m.same(g[c],fam[d]),bit=best['bit'])
        results[name]=dict(**best,**{k:v for k,v in info.items() if k!='bit'},losses=[r['validation'] for r in menu])
        results[name+'Full']=dict(**fit(np.einsum('tif,ij->tjf',np.eye(4)[pair],weights(g)),10),**info)
    return dict(models=results,switch=d.tolist(),family=fam[d].tolist(),input=sensors[5119:5123].tolist(),
                actual=Y[test][:3].tolist(),vote=y[test][:3].tolist())
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,change=world(i,False),level=world(i,True)) for i in range(1260,1280)]))
