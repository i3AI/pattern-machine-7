from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'243/run.py'))
def streams(seed):
    yield 'cycle',next(v for k,v in prev['streams'](seed) if k=='cycle')
    r=np.random.default_rng(seed);words=r.choice(32,2,replace=False).tolist();x=int(r.integers(32));z=[]
    for v in r.random(20480):
        bit=int(v<(.9 if x in words else .5));z.append(bit);x=(2*x+bit)%32
    yield 'word',np.array(z)
    gap=r.choice([4,6,8,10]);phase=(np.arange(20480)+r.integers(24))%24
    yield 'track',((phase==0)|(phase==gap)).astype(int)
    yield 'noise',r.integers(2,size=20480)
def run(bits,seed):
    z=bits.tolist();n=len(z);random=np.random.default_rng(seed+60000).integers(16,size=n).tolist()
    names=['recent','raw8','raw12','carry','local','random'];widths=[16,256,4096,256,256,256]
    keys=[[] for _ in names];out=[[] for _ in names]
    counts=[[[0]*w for _ in range(8)] for w in widths]
    msg=[0]*4;local=[0]*4;hist=0
    for t,v in enumerate(z):
        hist=(2*hist+v)%4096
        if t<3:continue
        lo=hist%16;states=[lo,hist%256,hist,msg[t%4]*16+lo,local[t%4]*16+lo,random[t]*16+lo]
        for idx in range(6):
            C=counts[idx];key=states[idx];past=keys[idx]
            for d in range(min(4,len(past))):
                k=past[-1-d];C[d][k]+=v;C[d+4][k]+=1
            past.append(key)
            if idx==0:P=[(C[j][key]+.5)/(C[j+4][key]+1) for j in range(4)]
            else:
                base=out[1 if idx==2 else 0][-1]
                P=[(C[j][key]+4*base[j])/(C[j+4][key]+4) for j in range(4)]
            out[idx].append(P)
            if idx in (0,3):
                code=sum((v>=.5)<<(3-j) for j,v in enumerate(P))
                (msg if idx else local)[t%4]=code
    keys=np.asarray(keys);out=np.array(out);sel=np.arange(12288,20476);pick=sel[:12]
    truth=bits[sel[:,None]+np.arange(1,5)]
    for t in [3,4,6,7,8,19,512,12288,20475]:
        if t>=7:
            for i,h in [(3,3),(4,0)]:
                assert keys[i,t-3]//16==int((out[h,t-7]>=.5)@[8,4,2,1])
        for idx in range(6):
            for j in range(4):
                positions=np.arange(3,t-j)
                pos=positions[keys[idx,positions-3]==keys[idx,t-3]]
                hits=bits[pos+1+j].sum()
                expected=(hits+.5)/(len(pos)+1) if not idx else (hits+4*out[1 if idx==2 else 0,t-3,j])/(len(pos)+4)
                assert abs(expected-out[idx,t-3,j])<1e-12
    M={};rows=[len(np.unique(k)) for k in keys]
    for i,k in enumerate(names):
        P=out[i,sel-3];loss=-np.log2(np.where(truth,P,1-P)).mean(0)
        assert np.isfinite(loss).all()
        M[k]=dict(bits=loss,mse=((P-truth)**2).mean(0),prob=P[:12],key=keys[i,pick-3],used=rows[i]+(rows[0] if i else 0)+(rows[1] if i==2 else 0),capacity=widths[i]+(16 if i else 0)+(256 if i==2 else 0))
    c=M['carry']['bits'][[0,3]]
    passed=np.all(c+.01<=M['recent']['bits'][[0,3]]) and np.all(c<=M['raw8']['bits'][[0,3]]+.01)
    return dict(models=M,inputs=bits[pick[:,None]+np.arange(-11,1)],truth=truth[:12],prior=out[3,pick-7],passed=bool(passed),repeat=bool(c[1]+.01<=M['local']['bits'][3]))
if __name__=='__main__':
    rows=[dict(seed=i,**{k:run(v,i) for k,v in streams(i)}) for i in range(14700,14720)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

