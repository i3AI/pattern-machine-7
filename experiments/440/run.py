from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prev439',here.parent/'439/run.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
p=prior.old
from pm7.integrated.r440.online import Online

def extension(seed,last):
    r=np.random.default_rng([seed,440])
    mat=p.old.prev.base.world(seed)[4]
    signs=2*r.integers(2,size=(4,4))-1
    v=r.normal(size=(4097,8)).view(complex);v[1:]*=np.sqrt(1-.94**2)
    for i,k in enumerate(np.repeat(.94*np.exp(.75j*signs),1024,axis=0)):v[i+1]+=v[i]*k
    motion=2*np.tanh(v[1:].view(float)@mat/2)
    off=409600+2048*(seed-43200)
    raw=(here.parent/'434/code.txt').read_bytes()[off:off+4096]
    code=np.unpackbits(np.frombuffer(raw,np.uint8)[:,None],axis=1).astype(float)*2-1
    y=r.normal(size=(4096,8))*np.sqrt(.19)
    offset=int(r.integers(1,128))
    q=prior.orth(r);change=prior.orth(np.random.default_rng([seed,438]))
    for i in range(len(y)):
        if (i-offset)%128==0:q=q@change
        y[i]+=.9*((code[-1] if i==0 else y[i-1])@q)
    return [v for v,t in prior.stream(seed,last)]+[motion,code,y]

def run(a,b,c,d,e):
    seed=a['seed'];assert seed==b['seed']==c['seed']==d['seed']==e['seed']
    net,delta=p.old.prev.prefix(a,b)
    net=p.old.fork(net,True)
    k=0
    for _,visit in p.old.prev.extension(seed):
        for y in visit:
            v,_=p.old.prev.observe(net,y,False)
            delta=max(delta,abs(np.array(v)-c['log'][k][-4:]).max());k+=1
    model=p.Response(net)
    for i,(y,t) in enumerate(p.blocks(seed,net.fast.previous.copy())):
        loss,state,w,_=model.step(y)
        delta=max(delta,abs(np.r_[loss,(y*y).mean(),((t-y)**2).mean(),state,w]-d['log'][i]).max())
    delta=max(delta,abs(model.flat.w-e['w']).max())
    unit=Online(net,model.flat.w)
    initial=net.fast.previous.copy()
    log=[];examples=[];counts=[]
    for j,v in enumerate(extension(seed,initial)):
        for k,y in enumerate(v.reshape(64,64,8)):
            x,trace=unit.block(y)
            counts.append(len(net.fast.reader.bank.models))
            for i,(pred,maps,g,h,f) in enumerate(trace):
                truth=y[i*8:i*8+8]
                losses=((pred-truth)**2).mean((1,2))
                if j<5:
                    s=e['loss'][j][k*8+i]
                    delta=max(delta,abs(losses[3]-s[-1]),abs(((maps-truth)**2).mean((1,2))-s[:13]).max())
                log.append(np.r_[losses,f.mean(1)])
                if k in (0,1,63) and i==0:
                    examples.append(dict(x=x[0],target=y[0],outputs=pred[:,0],inner=maps[:,0],g=g,h=h,f=f))
    assert delta<1e-10
    log=np.array(log).reshape(8,512,11)
    scores=log.mean(1)
    new=scores[[0,1,2,4]].mean(0)
    tests=[t[6]<=.8*t[5] and t[6]<=1.20*t[3]+.01 for t in (new,scores[-1])]
    tests.append(scores[3,6]<=1.05*scores[3,2])
    tests.extend(scores[5:7,6]<=1.10*scores[5:7,5]+.005)
    checks=[]
    for name,sl in [('late',slice(-64,None)),('early',slice(8,32))]:
        checks.append(log[5:7,sl,6].mean(1)<=1.20*np.array(c[name])[18:,4,0]+.005)
    tests.extend(checks[0])
    return dict(seed=seed,delta=delta,initial=initial,log=log,scores=scores,counts=counts,examples=examples,
                checks=tests,early=checks[1],passes=all(tests),rapid=all(checks[1]))
if __name__=='__main__':
    data=[json.loads((here.parent/str(n)/'results.json').read_text()) for n in (434,435,437,438,439)]
    out=[]
    for args in zip(*data):
        r=run(*args);out.append(r);print(r['seed'],r['passes'],r['rapid'],flush=True)
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
