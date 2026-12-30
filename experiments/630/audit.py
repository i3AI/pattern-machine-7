from pathlib import Path
import sys,importlib,json
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
mod=importlib.import_module('experiments.630.run')
from pm7.integrated.r630.motion import *
here=mod.here
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8)
def verify(k,r):
    saved={key:np.load(here/(key+'.npy'),mmap_mode='r')[k] for key in ['truth','values','pred','counts','align','delta']}
    y,visits=mod.src.world(k);truth=saved['truth']
    assert len(visits)==60
    assert set(tuple(v) for v in truth[:24]).isdisjoint(set(tuple(v) for v in truth[24:40]))
    eq(truth.sum(1),[2]*40+[1]*8+[2]*12)
    for i,visit in enumerate(visits):
        assert set(map(tuple,directions[truth[i]]))=={tuple(v[-2:]) for v in visit}
        for idx,*_ in visit:
            assert (24<=i<48)==(mod.src.meta['labels'][k][idx]>=5)
    tally=np.zeros((60,7,16),int)
    for t,p,x,L,U,_ in stream(y*2-1,k):
        i=t//24
        for j,a in enumerate((L[0],L[1],L[2],U[0],U[1],U[2],U[4])):
            val=np.packbits((a>0).astype('u1'),axis=1)[:,0]//16
            np.add.at(tally[i,j],val,1)
        if t%24==3:
            for s in r['samples']:
                if s['visit']!=i:continue
                j=s['i'];eq(x[j],s['x']);eq(y[t-3:t+1],s['frames'])
                eq([q[8*j:8*j+8] for q in L[:3]],s['child']);eq([q[j] for q in U[:3]+[U[4]]],s['upper'])
                for v,q,h in zip(s['local'],p,[8*j,j,j]):eq(v,q[:,h])
    eq(tally,saved['counts']);eq(tally[:,:3].sum(-1),2352);eq(tally[:,3:].sum(-1),294)
    frames=y.reshape(60,24,28,28)
    for j,dir in enumerate(directions):
        d=np.roll(frames[:,1:],-dir,axis=(2,3))-frames[:,:-1]
        eq(saved['align'][:,j],np.square(d).mean((1,2,3)))
    for j,a in enumerate(frames):
        eq(saved['delta'][j],np.histogram(np.diff(a,axis=0),bins=np.linspace(-1,1,17))[0]/(23*784))
    feats=[z/z.sum(1,keepdims=True) for z in tally.transpose(1,0,2)]+[saved['delta'],saved['align']]
    for j,f in enumerate(feats):
        z=(f-f[:24].mean(0))/np.maximum(f[:24].std(0),1e-6)
        A=np.column_stack([z,np.ones(60)])
        penalty=np.eye(A.shape[1])[:-1]
        W=np.linalg.lstsq(np.vstack([A[:24],penalty]),np.vstack([truth[:24],np.zeros((len(penalty),8))]),rcond=None)[0]
        eq(A@W,saved['pred'][:,j])
        flip=truth.copy();flip[24:]=~flip[24:]
        eq(read(f,flip),saved['pred'][:,j])
    for i,(p,b) in enumerate(zip(saved['pred'],truth)):
        ranked=np.mean([np.sign(p[:,a]-p[:,c])*.5+.5 for a in np.where(b)[0] for c in np.where(~b)[0]],0)
        hit=[np.mean([b[j] for j in sorted(range(8),key=lambda j:-x[j])[:int(b.sum())]]) for x in p]
        eq(saved['values'][i],[ranked,hit])
    v=saved['values'];eq(r['cost'],[v[24:40].mean(0),v[40:48].mean(0),v[48:].mean(0)])
    for s in r['samples']:
        i=s['visit'];eq(s['truth'],truth[i]);eq(s['pred'],saved['pred'][i])
        for x,a in zip(feats,s['features']):eq(x[i],a)
if __name__=='__main__':
    rows=json.load(open(here/'results.json'));assert len(rows)==12
    with ProcessPoolExecutor(3) as pool:list(pool.map(verify,range(12),rows))
    a=np.array([r['cost'] for r in rows]);eq([r['win'] for r in rows],a[:,:,0,3]>a[:,:,0,4])
    idx=np.random.default_rng([630,2]).choice(12,(50000,12))
    for h,s in zip([0,3],json.load(open(here/'estimates.json'))):
        v=a[:,0,0];d=v[:,h:h+1]-np.column_stack([v,np.full(12,.5)])
        eq(s,np.stack([d.mean(0),*np.quantile(d[idx].mean(1),[.025,.975],axis=0),(d>0).sum(0),d.min(0),d.argmin(0)],1))
    print('630 source, combinations, histograms, held-out independence, reader, rankings and intervals verified')
