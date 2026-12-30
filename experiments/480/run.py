from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s479',here.parent/'479/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r480.context import Codebook,describe,answers
load=prev.load
names=['Error','Raw','Change','Random','Domain','Global','Recent']
def score(pred,target,domain):
    err=((pred-target[:,None])**2).mean(3)
    m=np.stack([err[domain==j].mean(0) for j in range(2)])
    early=np.stack([err[domain==j][:4].mean(0) for j in range(2)])
    a=m.mean(0);pool=a.mean(1)
    def gates(k):
        return [*(a[k]<=.9*a[[3,5]].min(0)),*(m[:,k]<=1.1*m[:,5]+.005).ravel(),pool[k]<=1.05*pool[6]+.005]
    checks=[gates(j) for j in [0,1,2,4]]
    return dict(means=m,early=early,checks=checks,passed=list(map(all,checks)),prefer=pool[0]<=.95*min(pool[1:3]))
def run(r,v,z,ref,q):
    ch=prev.prev.prev.prev.prev.prev.prefix(r,v,z);seed=z['seed']
    s,p,b,t,cut=prev.data(ch,seed)
    assert np.allclose(b,ref['banks'][0])
    check=np.array(q['I']);assert np.allclose(p[check],np.array(q['pred'])[:,:,12]) and np.allclose(prev.answers(t,check),q['target'])
    split=cut+1024
    I=np.arange(31,len(s)-16,16)
    edges=np.array([0,1024,split,split+1024,len(s)])
    visit=np.searchsorted(edges,I,side='right')-1
    valid=(I-21>=edges[visit])&(I+16<edges[visit+1])
    tr=valid&(I<split);te=valid&(I>=split)
    train=answers(s,I[tr]);target=answers(t,I[te])
    feats=describe(s,p,I);prototypes=[];assign=[];pred=[];tables=[]
    for X in feats:
        model=Codebook()
        for x in X[I<split]:model.update(x)
        prototypes.append(model.means)
        ids=model.assign(X);assign.append(ids)
        table=np.stack([train[ids[tr]==j].mean(0) if np.any(ids[tr]==j) else train.mean(0) for j in range(4)])
        tables.append(table);pred.append(table[ids[te]])
    order=np.random.default_rng([seed,480]).permutation(te.sum())
    domain=visit%2
    pred.extend([pred[0][order],np.stack([train[domain[tr]==j].mean(0) for j in range(2)])[domain[te]],np.broadcast_to(train.mean(0),target.shape),answers(s,I[te]-16)])
    pred=np.stack(pred,1)
    return dict(seed=seed,I=I[te],domain=domain[te],feature=np.stack(feats,1)[te],prototypes=prototypes,states=np.stack(assign,1)[te],tables=tables,order=order,pred=pred,target=target,**score(pred,target,domain[te]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(*q) for q in zip(*map(load,[463,465,470,478,479]))],default=lambda x:x.tolist(),allow_nan=False))
