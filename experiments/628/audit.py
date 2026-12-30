from pathlib import Path
import sys,importlib,json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
module=importlib.import_module('experiments.628.run')
from pm7.integrated.r628.returning import *
here=module.here
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9)
def probe():
    r=np.random.default_rng(2026);w=r.normal(size=(4,16));bits=r.choice([-1.,1.],size=(64,4))
    p=bits@w;y=r.normal(size=p.shape)
    e=lambda a:((a-y)**2).mean(1)
    eq(utility(bits,p,y,w),np.stack([e(p-bits[:,i,None]*w[i])-e(p) for i in range(4)],1))
    raw=4*(module.src.world(0)[:108]-.5)
    def last(v):return list(stream(v,0))[-1]
    a=last(raw)
    for cut in (104,106):
        alt=raw.copy();alt[cut:]*=-1;b=last(alt)
        eq(a[8],b[8]);eq(a[7][-1],b[7][-1])
        if cut==106:
            for j in (1,3,4,5,9):eq(a[j],b[j])
def inspect(k,row,scores):
    y=module.src.world(k);r=np.random.default_rng([628,k]);values=[];worst=-np.inf
    total=np.zeros(4);G=np.zeros((33,33));H=np.zeros((33,16))
    for t,out,target,guess,bits,mask,q,h,p,W,fast,label in stream(4*(y-.5),k):
        total+=q.sum(0)
        eq(guess[4,0,0],total/((t//4+1)*392))
        idx=np.stack([r.permutation(4) for _ in range(196)]).reshape(49,4,4)
        eq(mask,np.argsort(idx,axis=-1)<2)
        a=add(q.reshape(49,32))
        eq(guess[2],(a@np.linalg.solve(G+np.eye(33),H)).reshape(49,4,4))
        G=.98*G+a.T@a;H=.98*H+a.T@bits.reshape(49,16)
        if t%24>15:continue
        eq(target,low(4*(y-.5),t+4).reshape(49,8,4)[:,:4])
        pred=[np.where(mask,g,bits) for g in guess]+[bits,None,guess[0],guess[3],guess[4],np.where(mask,guess[0],-bits)]
        for l,z in enumerate(pred):
            if z is None:eq(out[l],p[2])
            else:eq(out[l],(add(z.reshape(-1,4))@W).reshape(49,4,4))
        err=np.square(out/4-target/4).mean(-1)
        values.append(np.r_[err.mean((1,2)),(np.square(guess-bits)*mask).sum((1,2,3))/mask.sum(),((fast-label)**2).mean()/16])
        delta=err[0]-err[4]
        if t>=384 and delta.max()>worst:worst=delta.max();fail=t
        for s in row['samples']:
            if s['t']!=t:continue
            j,l=s['j'],s['l'];eq(delta[j,l],delta.max())
            for name,val in dict(x=None,frames=y[t-3:t+1],future=y[t+3],recent=y[t+1:t+3],q=q.reshape(49,8,4)[j],p=p[:,j,l],W=W,bits=bits[j,l],mask=mask[j,l],guess=guess[:,j,l],pred=out[:,j,l]/4+.5,target=target[j,l]/4+.5).items():
                if name!='x':eq(s[name],val)
            for v,a in zip(h,s['h']):eq(v[j],a)
    assert fail==row['samples'][-1]['t']
    eq(scores,values)
    avg=scores.reshape(6,32,17).mean(1)
    a,b=avg[k%2::2],avg[1-k%2::2]
    eq(row['cost'],np.vstack([a,b,a[1:].mean(0),b[1:].mean(0)]))
if __name__=='__main__':
    probe()
    rows=json.load(open(here/'results.json'));scores=np.load(here/'scores.npy')
    eq(scores[:,:,-1],np.load(here.parent/'627'/'scores.npy')[:,:,0])
    with ProcessPoolExecutor(3) as pool:list(pool.map(inspect,range(12),rows,scores))
    v=np.array([r['cost'] for r in rows]);eq([r['win'] for r in rows],v[:,6:,0]<v[:,6:,4])
    idx=np.random.default_rng([628,2]).choice(12,(50000,12))
    for i,s in enumerate(json.load(open(here/'estimates.json'))):
        a=v[:,6+i]
        d=np.column_stack([a[:,j]-a[:,0 if j<11 else 11] for j in range(16)])
        eq(s,np.stack([d.mean(0),*np.quantile(d[idx].mean(1),[.025,.975],axis=0),(d>0).sum(0),d.min(0),d.argmin(0)],1))
    print('628 masks, training, timing, full replay, fast regression, examples and interval checks passed')
