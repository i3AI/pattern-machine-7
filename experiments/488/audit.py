from run import *
from pm7.integrated.r488.recursive import Table
import pickle
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
def reference():
    rng=np.random.default_rng(488)
    for fixed in (False,True):
        u=Table(1,fixed)
        prev=np.zeros(8);keys=[];answers=[];ids=[]
        for i in range(512):
            y=rng.normal(size=8);y[rng.choice(8,2,replace=False)]=np.nan
            x=rng.normal(size=8);key=np.r_[x,prev*.5];answers.append(y)
            if i<32:k=i
            else:
                center=np.array(keys[:32]) if fixed else np.stack([np.mean(np.array(keys)[np.array(ids)==j],0) for j in range(32)])
                k=np.argmin(((center-key)**2).sum(1))
            support=np.array(answers)[1:][np.array(ids,dtype=int)==k]
            global_rate=np.nansum(answers,0)/np.maximum(1,np.isfinite(answers).sum(0))
            prev=(4*global_rate+np.nansum(support,0))/(4+np.isfinite(support).sum(0))
            eq(u.advance(x[None],y[None])[0],prev);keys.append(key);ids.append(k)
def main():
    reference()
    rows=json.loads((here/'results.json').read_text());stat=json.loads((here/'estimates.json').read_text())
    other=json.loads((here.parent/'486/results.json').read_text())
    s,m=inputs()
    unit=Stack(1)
    for i in range(512):
        unit.group(np.where(m[:1,i],s[:1,i],np.nan),i//256%2)
    saved=pickle.dumps(unit)
    clone=copy.deepcopy(unit);alt=copy.deepcopy(unit)
    v=np.where(m[:1,8192],s[:1,8192],np.nan)
    p,f,*_=clone.group(v,0);q,g,*_=alt.group(-v,0)
    eq(p,q);eq(f[:,0],g[:,0]);assert pickle.dumps(unit)==saved
    for j,r in enumerate(rows):
        assert r['seed']==other[j]['seed']==48600+j
        for t,z in enumerate(r['scores']):
            a=np.array(z['loss']).reshape(4,128,7);b=np.array(z['fast_loss']).reshape(4,128,3)
            eq(a.mean(1),z['visits']);eq(a[2:,:16].mean(1),z['early']);eq(b.mean(1),z['fast'])
            assert z['samples'][-1]['i']==np.argmax((a[:,:,0]-a[:,:,1]).ravel())
            if j==0 and t==0:eq(z['samples'][0]['slow'][:6],p[0])
            for e in z['samples']:
                i=e['i'];h=~m[j,8192+i,0];v=s[j,8192+i]
                eq(e['mask'],~h);eq(e['truth'],v)
                y=np.where(v>=0,1.,-1.);eq(e['target'],y.mean(0))
                eq(a[i//128,i%128],((np.array(e['slow'])[:,h]-y[:,h].mean(0))**2).mean(-1))
                eq(b[i//128,i%128],((np.array(e['fast'])[:,:,h]-y[:,None,h])**2).mean((0,2)))
                eq(np.array(e['fast'])[1:,0],e['emitted'][:-1])
                for original in other[j]['scores'][1][2*t]['examples']:
                    if original['i']//4==i:
                        l=original['i']%4
                        eq(e['prior'][l],original['p'][0][2]);eq(e['state'][l],original['p'][1][2])
    idx=np.random.default_rng([488,2]).integers(0,16,(50000,16))
    w=np.array([np.bincount(r,minlength=16) for r in idx])/16
    for key in stat:
        a=np.array([[r[key] for r in row['scores']] for row in rows])
        if key!='early':a=a.reshape(16,2,2,2,-1).mean(2)
        eq(stat[key]['error'],a.mean(0))
        gain=(a[...,1:]-a[...,:1])*100/a[...,1:]
        for t in [0,1]:
            for d,v in enumerate([gain[:,t,0],gain[:,t,1],gain[:,t].mean(1)]):
                lo,hi=np.quantile(w@v,[.025,.975],axis=0)
                eq(stat[key]['effect'][t][d],np.c_[v.mean(0),lo,hi,(v>0).sum(0),v.min(0)])
    print('tables, timing, masks, Pair, example losses and statistical comparisons verified')
if __name__=='__main__':main()
