from run import *
from pm7.integrated.r489.teaching import gradient,transmit
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
def verify_gradient():
    r=np.random.default_rng(321)
    a,b,c,x,z,y=[r.normal(size=k) for k in [(8,17),(8,17),(8,9),(4,17),(9,),8]]
    y[[1,4]]=np.nan
    def loss():
        h=np.tanh(x@a.T);k=np.r_[h.mean(0),z];u=np.tanh(b@k)
        d=c@np.r_[u,1]-y
        return np.nansum(d*d)/12,h,k,u,d
    _,h,k,u,d=loss()
    db,dc,g=gradient(d[None],b[None],c[None],u[None],k[None])
    da=transmit(g,h[None],x[None])
    for v,expected in [(a,da),(b,db),(c,dc)]:
        for idx in np.ndindex(v.shape):
            val=v[idx];v[idx]=val+1e-5;p=loss()[0];v[idx]=val-1e-5;q=loss()[0];v[idx]=val
            eq((p-q)/2e-5,expected[0][idx])
def main():
    verify_gradient()
    s,m=prev.inputs();u=Network(seeds)
    init=u.fast.W.copy()
    for j in [1,2]:eq(init[:16],init[j*16:(j+1)*16])
    for i in range(4):
        x=np.where(m[:,i],s[:,i],np.nan)
        if i==2:
            v=copy.deepcopy(u)
            # Zero only the saved Jacobian of the previous fast block.
            v.saved=(np.ones_like(v.saved[0]),v.saved[1])
            v.block(x)
            a=copy.deepcopy(u);q=a.block(-x)
        p=u.block(x)
        if i==2:
            eq(p[0],q[0]);eq(p[1][:,0],q[1][:,0])
            assert np.linalg.norm(u.fast.W[:16]-v.fast.W[:16])>1e-5
            eq(v.fast.W[:16],u.fast.W[16:32]);eq(v.slow.W,u.slow.W)
    eq(init[32:],u.fast.W[32:])
    rows=json.loads((here/'results.json').read_text())
    old=json.loads((here.parent/'488/results.json').read_text())
    stats=json.loads((here/'estimates.json').read_text())
    for j,r in enumerate(rows):
        assert r['seed']==old[j]['seed']==seeds[j]
        for t,z in enumerate(r['scores']):
            a=np.array(z['loss']).reshape(4,128,6);b=np.array(z['fast_loss']).reshape(4,128,4)
            eq(a.mean(1),z['visits']);eq(a[2:,:16].mean(1),z['early']);eq(b.mean(1),z['fast']);eq(b[2:,:16].mean(1),z['startfast'])
            assert z['samples'][-1]['i']==np.argmax((a[:,:,0]-a[:,:,1]).ravel())
            o=old[j]['scores'][t]
            eq(a[:,:,5].ravel(),np.array(o['loss'])[:,1]);eq(b[:,:,3].ravel(),np.array(o['fast_loss'])[:,2])
            for l,e in enumerate(z['samples']):
                i=e['i'];h=~m[j,8192+i,0];v=s[j,8192+i]
                eq(e['mask'],~h);eq(e['truth'],v)
                y=np.where(v>=0,1.,-1.);eq(e['target'],y.mean(0))
                eq(a[i//128,i%128,:5],((np.array(e['slow'])[:,h]-y[:,h].mean(0))**2).mean(-1))
                eq(b[i//128,i%128,:3],((np.array(e['fast'])[:,:,h]-y[:,None,h])**2).mean((0,2)))
                if l<11:
                    for key in ['state','prior','truth','target']:eq(e[key],o['samples'][l][key])
    idx=np.random.default_rng([489,2]).integers(0,16,(50000,16))
    w=np.array([np.bincount(r,minlength=16) for r in idx])/16
    for key in stats:
        a=np.array([[r[key] for r in row['scores']] for row in rows])
        if key in ('fast','visits'):a=a.reshape(16,2,2,2,-1).mean(2)
        eq(stats[key]['error'],a.mean(0))
        gain=(a[...,1:]-a[...,:1])*100/a[...,1:]
        for t in [0,1]:
            for d,v in enumerate([gain[:,t,0],gain[:,t,1],gain[:,t].mean(1)]):
                lo,hi=np.quantile(w@v,[.025,.975],axis=0)
                eq(stats[key]['effect'][t][d],np.c_[v.mean(0),lo,hi,(v>0).sum(0),v.min(0)])
    print('gradients, delayed path, controls, temporal exclusion, losses and statistics verified')
if __name__=='__main__':main()
