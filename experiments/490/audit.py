from run import *
from pm7.integrated.r490.channel import init,Unit
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
def validate():
    s,m=prev.inputs()
    for w in widths:
        rng=np.random.default_rng(w)
        model=System(seeds[:2],w)
        for i in range(6):
            v=np.where(m[:2,i],s[:2,i],np.nan)
            neg=copy.deepcopy(model)
            u=copy.deepcopy(model.slow)
            pred,msg,h,f,*_=model.block(v)
            shifted,ms,_,f2,*_=neg.block(-v)
            eq(pred,shifted);eq(msg,ms);eq(f[:,0],f2[:,0])
            if i>0:
                assert (np.abs(msg)==1).all()
                eq(msg[:,0],sign(f[:,0,0]))
                eq(msg[:,1],sign(h[:,-1]));eq(msg[:,2],sign(h.mean(1)))
            # Upper inputs contain only the current signs and upper history.
            eq(model.slow.x[:,:8],np.concatenate(np.moveaxis(model.msg,1,0)))
            eq(model.slow.x[:,8:-1],u.h)
        a=Unit(init(seeds[0],w)[0][None]);a.V[:]=rng.normal(size=a.V.shape)*.1
        y=rng.normal(size=(1,8));y[:,::5]=np.nan
        a.step(rng.normal(size=(1,8)),y)
        W=a.W.copy();V=a.V.copy();x=a.x[0].copy()
        def loss():
            return np.nansum((V[0]@np.r_[np.tanh(W[0]@x),1]-y[0])**2)/12
        a.step(rng.normal(size=(1,8)),y)
        for arr,new,rate in [(W,a.W,.08),(V,a.V,.64/w)]:
            for k in rng.choice(arr.size,64,replace=False):
                orig=arr.flat[k];arr.flat[k]=orig+1.e-5;p=loss();arr.flat[k]=orig-1.e-5;q=loss();arr.flat[k]=orig
                eq((orig-new.flat[k])/rate,(p-q)/2e-5)
    return s,m
def main():
    s,m=validate()
    rows=json.loads((here/'results.json').read_text());old=json.loads((here.parent/'486/results.json').read_text())
    est=json.loads((here/'estimates.json').read_text())
    for j,r in enumerate(rows):
        assert r['seed']==old[j]['seed']==seeds[j]
        for c,w in enumerate(widths):
            proj=init(seeds[j],w)[3]
            for t,z in enumerate(r['scores'][c]):
                a=np.array(z['loss']).reshape(4,128,5);b=np.array(z['fast_loss']).reshape(4,128,2)
                eq(a.mean(1),z['visits']);eq(a[2:,:16].mean(1),z['early']);eq(b.mean(1),z['fast'])
                assert z['samples'][-1]['i']==np.argmax((a[:,:,0]-a[:,:,1]).ravel())
                for e in z['samples']:
                    i=e['i'];h=~m[j,8192+i,0];v=s[j,8192+i]
                    eq(e['mask'],~h);eq(e['truth'],v)
                    y=np.where(v>=0,1.,-1.);eq(e['target'],y.mean(0))
                    eq(a[i//128,i%128],((np.array(e['slow'])[:,h]-y[:,h].mean(0))**2).mean(-1))
                    eq(b[i//128,i%128],((np.array(e['fast'])[:,:,h]-y[:,None,h])**2).mean((0,2)))
                    hist=np.array(e['history'])
                    eq(e['msg'],sign(np.stack([e['fast'][0][0],hist[-1],hist.mean(0),proj@hist.ravel()])))
                    for o in old[j]['scores'][1][2*t]['examples']:
                        if o['i']//4==i:
                            l=o['i']%4;eq(e['prior'][l],o['p'][0][2]);eq(e['post'][l],o['p'][1][2])
        for t in range(2):
            a,b=[q[t] for q in r['scores']]
            eq(np.array(a['bits'])[:,1:3],np.array(b['bits'])[:,1:3])
    idx=np.random.default_rng([490,2]).integers(0,16,(50000,16))
    weights=np.array([np.bincount(r,minlength=16) for r in idx])/16
    def inspect(g,ref):
        lo,hi=np.quantile(weights@g,[.025,.975],axis=0)
        eq(ref,np.c_[g.mean(0),lo,hi,(g>0).sum(0),g.min(0)])
    for key in est:
        a=np.array([[[z[key] for z in q] for q in row['scores']] for row in rows])
        if key!='early':a=a.reshape(16,2,2,2,2,-1).mean(3)
        eq(est[key]['error'],a.mean(0))
        g=(a[...,1:]-a[...,:1])*100/a[...,1:]
        for t in range(2):
            for d,z in enumerate([g[:,:,t,0],g[:,:,t,1],g[:,:,t].mean(2)]):
                for c in range(2):inspect(z[:,c],est[key]['effect'][c][t][d])
                inspect(z[:,1]-z[:,0],est[key]['change'][t][d])
    print('checked gradients, discrete messages, timing, Pair, examples, costs in scores and paired effects')
if __name__=='__main__':main()
