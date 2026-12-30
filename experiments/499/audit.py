from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)
def verify():
    rows=json.loads((here/'results.json').read_text())
    data=list(visits())
    for v,t,x,a,y in data:
        assert (np.isfinite(y).sum(1)==6).all()
        if t:check(data[v*H+t-1][4],x)
        assert (np.abs(np.nan_to_num(y[24:]))<=1).all()
        shift=np.roll(x[24:],1,1)
        target=np.where(a[24:]!=0,a[24:],shift)
        mask=np.isfinite(target+y[24:])
        check(target[mask],y[24:][mask])
    # Put register-first learners in the first half and motor-first in the second.
    shared=Bank(96,np.arange(96))
    sep=Bank(48,np.arange(48))
    fresh=Bank(48,np.arange(48))
    for pos in range(4):
        v=pos//2
        ix=np.roll(np.arange(48),24*(1-pos%2))
        costs=[];trust=[]
        for t in range(H):
            _,_,x,a,y=data[v*H+t]
            if pos%2==0:
                if not t:references=[]
                p=sep.tick(x,a,y)[0][5]
                q=fresh.tick(x,a,y)[0][5] if v else p
                references.append((p,q))
            p,q=references[t]
            shared.base.s.B[48:]=np.eye(8)
            args=[np.vstack([arr[ix],arr[ix]]) for arr in [x,a,y]]
            if t==377:
                import copy
                trial=copy.deepcopy(shared).tick(args[0],args[1],-args[2])[0]
            pred,w,_=shared.tick(*args)
            if t==377:check(pred,trial)
            out=np.stack([pred[5,ix],pred[2,ix],pred[1,ix],p,q,pred[5,48+ix],np.nan_to_num(x)])
            if pos==0:check(out[0],p)
            trust.append(w[0,0,ix])
            c=np.nansum((out-y)**2,2).T/6
            costs.append(c)
            if t in [0,127,511,3071]:
                j=[0,127,511,3071].index(t)
                sam=[r['blocks'][pos]['samples'][j] for r in rows]
                for key,value in [('x',x),('y',y),('a',a),('pred',out.transpose(1,0,2)),('err',c)]:
                    check(np.array([e[key] for e in sam],float),value)
        check(np.array(costs).reshape(24,128,48,7).mean(1).transpose(1,0,2),[r['blocks'][pos]['cost'] for r in rows])
        check(np.array(trust).reshape(24,128,48).mean(1).T,[r['blocks'][pos]['trust'] for r in rows])
        print(pos,flush=True)
    est=json.loads((here/'estimates.json').read_text())
    idx=np.random.default_rng([499,2]).integers(0,24,(50000,24))
    for z,(i,j,k) in zip(est,[(2,0,4),(2,0,1),(2,16,24),(2,0,24),(0,0,24),(0,0,4)]):
        c=np.array([np.mean([r['blocks'][h]['cost'][j:k] for h in (i,i+1)],(0,1)) for r in rows]).reshape(2,24,7)
        check(c.mean(1),z['cost'])
        for g,v in enumerate(c):
            for a,m in enumerate([0,5]):
                for b in range(7):
                    d=100*(v[:,b]-v[:,m])/v[:,b]
                    check([d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()],z['effects'][g][a][b])
    print('checked register dynamics on visible pairs, both orders, controls, future exclusion, stored examples, costs and intervals')
if __name__=='__main__':verify()
