from pathlib import Path
import sys,json,numpy as np,importlib.util
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parents[1]),str(here.parent/'434')]
spec=importlib.util.spec_from_file_location('baseline434',here.parent/'434/run.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from pm7.integrated.r436.capacity import expanded,observe,Lifetime

def extension(seed):
    r=np.random.default_rng([seed,436])
    mat=base.world(seed)[4]
    w=[np.linalg.qr(r.normal(size=(8,8)))[0] for _ in range(8)]
    def process(j):
        v=r.normal(size=(1025,8));v[1:]*=np.sqrt(1-.9**2)
        for i in range(1024):v[i+1]+=.90*(v[i]@w[j])
        return v[1:].reshape(16,64,8)
    def motion():
        signs=2*r.integers(2,size=(4,4))-1
        v=r.normal(size=(4097,8)).view(complex);v[1:]*=np.sqrt(1-.94**2)
        for i,k in enumerate(np.repeat(.94*np.exp(.75j*signs),1024,axis=0)):v[i+1]+=v[i]*k
        return 2*np.tanh(v[1:].view(float).reshape(64,64,8)@mat/2)
    off=360448+2048*(seed-43200)
    raw=(here.parent/'434/code.txt').read_bytes()[off:off+8192]
    code=np.unpackbits(np.frombuffer(raw,np.uint8)[:,None],axis=1).reshape(2,64,64,8).astype(float)*2-1
    rows=[]
    for i in range(2):
        for j in (range(8) if i==0 else r.permutation(8)):rows.append((int(j),process(j)))
        rows.extend([(8,motion()),(9,code[i])])
    return rows

def prefix(a,b):
    initial,visits,_=base.stream(a['seed']);net=Lifetime(initial)
    delta=0;k=0
    for v in visits:
        for y in v:
            p,t,w,s,_=net.trial(y)
            q=np.r_[((p-t)**2).mean((2,3)).T.ravel(),w.mean(1)]
            delta=max(delta,float(abs(np.asarray(a['log'][k][2:])-s).max()),float(abs(np.asarray(b['log'][k][2:])-q).max()));k+=1
    assert delta<1e-10 and k==len(a['log'])==len(b['log'])
    return net,delta

def evaluate(l):
    visits=[l[l[:,0]==i,3:].reshape(-1,3,4) for i in range(20)]
    late=np.array([v[-8:].mean(0) for v in visits])
    early=np.array([v[1:4].mean(0) for v in visits])
    first=np.array([v[0] for v in visits])
    new=late[:8,:,0].mean(0);back=late[10:18,:,0].mean(0);old=late[18:,:,0]
    recall=early[10:18,:,0].mean(0)
    checks=[l[-1,10]>28,new[1]<=.75*new[0],back[1]<=.75*back[0],new[1]<=1.25*new[2]+.01,all(old[:,1]<=1.2*old[:,0]+.005)]
    return dict(late=late,early=early,first=first,checks=checks,passes=bool(all(checks)),viable=bool(max(new[2],late[:8,0,2].mean())<.30),recall=bool(recall[1]<=.8*recall[2]))

def run(a,b):
    net,delta=prefix(a,b);seed=a['seed']
    nets=[net,expanded(net)];entry=len(net.fast.reader.bank.models)
    l=[];examples=[]
    for i,(j,visit) in enumerate(extension(seed)):
        fresh=Lifetime(net.fast.previous.copy())
        for k,y in enumerate(visit):
            values,trace=zip(*(observe(m,y,k in (0,1,len(visit)-1)) for m in [*nets,fresh]))
            l.append([i,j,k,*np.ravel(values)])
            if trace[0] is not None:examples.append(dict(visit=i,kind=j,t=k,models=trace))
    l=np.array(l)
    return dict(seed=seed,delta=delta,entry=entry,log=l,examples=examples,**evaluate(l))
if __name__=='__main__':
    a,b=[json.load(open(here.parent/str(n)/'results.json')) for n in (434,435)]
    rows=[]
    for x,y in zip(a,b):
        r=run(x,y);print(r['seed'],r['entry'],r['checks'],flush=True);rows.append(r)
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
