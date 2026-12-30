from pathlib import Path
import sys,json,numpy as np,runpy,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.v1 import Network
from pm7.transfer_v1 import advance,Probe
prev=runpy.run_path(str(here.parent/'296/run.py'))
generate=prev['generate'];worlds=prev['worlds']
def run():
    seeds=range(29700,29720)
    data,mask=zip(*(generate(s) for s in seeds))
    X=np.concatenate(data);m=np.repeat(np.array(mask),3,axis=0)
    n=len(X);nets=[Network(n,8,k) for k in ['connected','parallel']]
    for i in range(4096):
        for net in nets:net.observe(np.where(m[:,i,None],X[:,i],np.nan),m[:,i])
    def parameters():
        return [net.errors.copy() for net in nets]+[v.copy() for net in nets for unit in (net.fast,net.slow) for v in (unit.weights,unit.inv)]
    par=parameters()
    U=np.stack([np.random.default_rng([s,w,297]).normal(size=8) for s in seeds for w in range(3)])
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    def process(offset):
        signal=np.concatenate([generate(s+offset)[0] for s in seeds])
        rows=[];targets=[];prefix=copy.deepcopy(nets[0])
        for t in range(4096):
            if t>=128 and t%16==0:
                recent=signal[:,t-8:t]
                f=nets[0].fast.forecast;h=nets[0].slow.forecast
                rows.append(dict(first=f,slow=h,together=np.hstack([f,h]),parallel=np.hstack([nets[1].fast.forecast,nets[1].slow.forecast]),recent=recent[:,-2:].reshape(n,-1),pooled=recent.reshape(n,2,4,8).mean(2).reshape(n,-1),history=recent.reshape(n,-1),constant=np.zeros((n,1))))
                targets.append((signal[:,t+8:t+16].mean(1)*U).sum(1))
            for net in nets:advance(net,signal[:,t])
        for value in signal[:,:128].transpose(1,0,2):advance(prefix,value)
        assert np.array_equal(rows[0]['together'],np.hstack([prefix.fast.forecast,prefix.slow.forecast]))
        return {k:np.stack([r[k] for r in rows],1) for k in rows[0]},np.stack(targets,1),signal[:,128:132]
    A,y,_=process(100000);B,test,actual=process(200000)
    assert all(np.array_equal(v,w) for v,w in zip(par,parameters()))
    assert test.shape==(n,248)
    rows=[]
    for j in range(n):
        if j%3==0:rows.append(dict(seed=seeds[j//3]))
        models={}
        for k in A:
            p=Probe(A[k][j,:32],y[j,:32])(B[k][j])
            models[k]=dict(loss=((p-test[j])**2).mean(),pred=p[:6],width=A[k].shape[2])
        zero=Probe(np.zeros((32,16)),y[j,:32])(np.zeros((248,16)))
        assert np.allclose(zero,y[j,:32].mean())
        for v in models.values():v['relative']=v['loss']/models['constant']['loss']
        loss=models['together']['loss']
        rows[-1][worlds[j%3]]=dict(models=models,vector=U[j],views=B['history'][j,:6].reshape(6,8,8),message=B['together'][j,:6],parallel=B['parallel'][j,:6],target=test[j,:6],actual=actual[j],transfer=loss<=.9*models['constant']['loss'],added=all(loss<=.95*models[k]['loss'] for k in ('first','pooled')),path=loss<=.95*models['parallel']['loss'])
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
