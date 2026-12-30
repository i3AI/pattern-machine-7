from pathlib import Path
import numpy as np,importlib.util,json,itertools,math
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'077/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
policy=np.array(list(itertools.product(range(3),repeat=6)))
mask=(policy>0)@(2**np.arange(6))
lg=[np.array([math.lgamma(i+j)-math.lgamma(j) for i in range(147457)]) for j in [.5,1.5,3]]
def evidence(cnt):
    return lg[0][cnt].sum((1,2))-lg[1 if cnt.shape[2]==3 else 2][cnt.sum(2)].sum(1)
def counts(x,y):
    T,B=x.shape
    # Group policies by their write locations. The last written symbol suffices.
    c=np.empty((729,12,3),int);s=np.empty((729,12,6),int)
    time=np.arange(T)[:,None];track=np.arange(B)
    for code in range(64):
        ix=np.where(mask==code)[0]
        t=np.maximum.accumulate(np.where((code>>x)&1,time,-1),axis=0)
        last=np.where(t<0,6,x[t,track])
        value=np.column_stack([policy[ix]==2,np.zeros(len(ix),int)])
        for n,z,target in [(3,7*x+last,y),(6,(7*x+last)[:-1],x[1:])]:
            freq=np.bincount((z*n+target).ravel(),minlength=42*n).reshape(6,7,n)
            one=(value@freq.transpose(1,0,2).reshape(7,-1)).reshape(len(ix),6,n)
            out=c if n==3 else s
            out[ix,0::2]=freq.sum(1)-one;out[ix,1::2]=one
    return c,s
def distribution(n):return (n+.5)/(n.sum(-1,keepdims=True)+n.shape[-1]*.5)
def encode(x,p):
    z=p[x];T,B=x.shape
    t=np.maximum.accumulate(np.where(z>0,np.arange(T)[:,None],-1),axis=0)
    return 2*x+np.where(t<0,0,z[t,np.arange(B)]-1)
def evaluate(s,q,w):
    y=s['y'];d=s['d'];g=s['g'];ok=q.argmax(-1)==y
    sel=[0,128,1,129]
    return dict(paired=(ok[:,:128]&ok[:,128:])[d[:,:128]].mean(),false=(~ok[~d]).mean(),
        mass=np.take_along_axis(q[d],y[d,None],1).mean(),direction=(q[d][:,1:].argmax(1)+1==y[d]).mean(),
        write=w[g].mean(),other=w[~g].mean(),examples=q[:,sel].transpose(1,0,2).round(5).tolist(),
        gates=w[:,sel].T.astype(int).tolist())
def world(seed,control):
    rng=np.random.default_rng(seed)
    tr=m.scene(rng,'train',control);tests={k:m.scene(rng,k,control) for k in ['near','far']}
    # Integer key uniquely identifies occupied cell types, each appearing at most once here.
    def symbols(s):return s['x'].astype(int)@(2**np.arange(16))
    u=symbols(tr)
    keys,idx=np.unique(u,return_index=True);keys=keys[idx.argsort()]
    assert len(keys)==6
    def ids(s):
        same=symbols(s)[:,:,None]==keys
        assert np.all(same.sum(2)==1)
        return same.argmax(2)
    x=ids(tr);out={}
    labeled=np.array([np.flatnonzero(x.ravel()==k)[0] for k in range(6)])
    given=np.where(tr['g'].ravel()[labeled],1+tr['bright'].ravel()[labeled],0)
    oracle=int(np.where((policy==given).all(1))[0][0])
    random=rng.choice(729,24,replace=False)
    for k,s in tests.items():
        s['ids']=ids(s)
        out[k]=dict(width=s['width'],runs=[],examples=[dict(green=int(s['green'][j%128]),blue=int(s['blue'][j%128]),
            dot=s['dot'][:,j%128].tolist(),bright=s['bright'][:,j].tolist(),actual=s['y'][:,j].tolist(),
            ids=s['ids'][:,j].tolist()) for j in [0,128,1,129]])
    for T in [192,4608]:
        y=tr['y'][:T];a=x[:T]
        c,r=counts(a,y)
        e=evidence(c);f=evidence(r)
        picks=dict(search=int(e.argmax()),scene=int(f.argmax()),subset=int(random[e[random].argmax()]),given=oracle)
        for j in picks.values():
            assert np.array_equal(c[j],np.bincount((3*encode(a,policy[j])+y).ravel(),minlength=36).reshape(12,3))
        prev=lambda z:6*z+np.vstack([np.zeros_like(z[:1]),z[:-1]])
        table=distribution(np.bincount((3*prev(a)+y).ravel(),minlength=108).reshape(36,3))
        current=distribution(c[0,0::2])
        for k,s in tests.items():
            z=s['ids'];models={}
            for name,j in picks.items():
                q=distribution(c[j])[encode(z,policy[j])]
                models[name]=dict(**evaluate(s,q,policy[j][z]>0),policy=policy[j].tolist())
            models['current']=evaluate(s,current[z],np.zeros_like(z))
            models['previous']=evaluate(s,table[prev(z)],np.ones_like(z))
            out[k]['runs'].append(dict(models=models,ties=int(np.isclose(e,e.max(),rtol=0,atol=1e-7).sum())))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,signal=world(i,False),control=world(i,True)) for i in range(1520,1540)]))
