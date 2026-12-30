from run import *
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-8)
def verify():
    rows=json.loads((here/'results.json').read_text())
    data=list(visits(True))
    m=Lifetime(96);loss=np.ones((2,96))
    for pos in range(4):
        ix=np.roll(np.arange(96).reshape(2,48),24*(pos%2),1)[::-1].ravel()
        cost=[];weights=[]
        for v,t,x,a,y in data[pos//2*H:(pos//2+1)*H]:
            check(a[:48],a[48:])
            assert np.array_equal(np.isnan(y[:48]),np.isnan(y[48:]))
            prior=(loss+1e-8)**-4
            w=(prior[0]/prior.sum(0))[ix]
            l,_,_,d,_=m.tick(x[ix],a[ix],y[ix])
            l=l[ix];d=d[ix]
            z=w[:,None]
            out=np.stack([l,d,(l+d)/2,z*d+(1-z)*l,z*l+(1-z)*d])
            err=np.nansum((out-y)**2,2)/6
            loss=(loss*63+err[:2,ix])/64
            cost.append(err.T);weights.append(w)
            if t in (0,127,511,3071):
                j=[0,127,511,3071].index(t)
                sam=[r['blocks'][pos]['samples'][j] for r in rows]
                for key,value in [('x',x),('y',y),('a',a),('pred',out.transpose(1,0,2)),('err',err.T),('w',w)]:
                    check(np.array([e[key] for e in sam],float),value)
        check(np.array(cost).reshape(24,128,96,5).mean(1).transpose(1,0,2),[r['blocks'][pos]['cost'] for r in rows])
        check(np.array(weights).reshape(24,128,96).mean(1).T,[r['blocks'][pos]['weight'] for r in rows])
        print(pos,flush=True)
    idx=np.random.default_rng([500,2]).integers(0,24,(50000,24))
    def stat(d):return [d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),(d>0).sum(),d.min(),d.argmin()]
    for z,(i,j) in zip(json.loads((here/'estimates.json').read_text()),[(0,4),(0,1),(16,24),(0,24)]):
        orders=np.array([[np.mean(b['cost'][i:j],0) for b in r['blocks'][2:]] for r in rows]).reshape(4,24,2,5)
        c=orders.mean(2)
        check(orders.mean(1),z['orders']);check(c.mean(1),z['cost'])
        adv=100*(c[:,:,1]-c[:,:,0])/c[:,:,1]
        check([stat(x) for x in adv],z['advantage'])
        check(stat((adv[2]+adv[3]-adv[0]-adv[1])/2),z['interaction'])
        for k in range(4):
            q=100*(c[:,:,k]-c[:,:,4])/c[:,:,k]
            for h,d in enumerate([*q,q.mean(0)]):check(stat(d),z['effects'][h][k])
    print('verified rotations before masking, paired inputs, forecasts using earlier errors, all costs, contrasts and worst seeds')
if __name__=='__main__':verify()
