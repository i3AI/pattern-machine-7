from run import *
from pm7.integrated.r528.look import forecasts
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
rows=json.loads((here/'results.json').read_text())
for k,r in enumerate(rows):
    B,practice,scenes=parent.world(k);W=np.array(previous[k]['weights'][0]);check(B,previous[k]['bank'])
    labels=np.array(parent.base.meta['labels'][k]);assert max(labels[:48])<5<=min(labels[48:80])
    pairs=practice_pairs(practice,B,W,k);assert len(pairs)==432
    beta=np.linalg.lstsq(np.vstack([pairs[:,:9],np.eye(9)]),np.r_[pairs[:,9],np.zeros(9)],rcond=None)[0]
    check(beta,r['beta'])
    g=np.random.default_rng([528,k,1]);first=[]
    for j,(y,obs,a,mask) in enumerate(scenes):
        t=a+2;order=g.permutation(16)
        for m in range(2):
            z=r['records'][2*j+m];v=obs[m,t-5:t+1]
            preds,orig,act,info=test(v,y[m,t],B,W,beta,order)
            check(act,z['act'])
            if j==0:
                check(orig,previous[k]['samples'][2*m]['out'][0])
                check(test(v,np.zeros((28,28)),B,W,beta,order)[2],act)
            l=info['local'];b=info['replay'];o=v[-1]
            for i in range(16):
                h,u=divmod(i,4);p=np.s_[h*7:h*7+7,u*7:u*7+7]
                sx=[1]+[s[p].sum() for s in (o,b,l,(b-o)**2,(l-o)**2,(l-b)**2,np.maximum(0,b-o)**2,abs(o-v[-2]))]
                check(sx,info['features'][i])
                if i in act or j==0:
                    alt=v[1:].copy();alt[-1][p]=y[m,t][p];check(forecasts(alt,B,W)[0],preds[i])
            scores=info['scores'];check(scores[:,order].max(1),scores[np.arange(5),act])
            err=((preds-y[m,t+1])**2).mean((1,2));check(err,z['loss'])
            check(z['cost'],np.r_[err[act],err.mean(),((orig-y[m,t+1])**2).mean(),err.min()])
            for e in r['samples']:
                if (j,m)!=(e['scene'],e['turned']):continue
                for key,value in [('history',v),('actual',y[m,t]),('target',y[m,t+1]),('outputs',preds),('original',orig),('act',act),('loss',err),('cost',z['cost'])]:check(value,e[key])
                for key,value in info.items():check(value,e['info'][key])
    a=np.array([v['cost'] for v in r['records']]).reshape(16,2,8)
    check(r['cost'],np.vstack([a.mean((0,1)),a.mean(0)]))
s=json.loads((here/'estimates.json').read_text());idx=np.random.default_rng([528,2]).integers(0,12,(50000,12))
c=np.array([r['cost'] for r in rows]);check(s['cost'],c.mean(0))
for i,j,b in np.ndindex(3,8,8):
    v=c[:,i,b];d=100*(v-c[:,i,j])/v
    check(s['effects'][i][j][b],[d.mean(),*np.percentile(d[idx].mean(1),[2.5,97.5]),sum(d>0),min(d),d.argmin()])
print('verified frozen predictions, selected and alternative patches, fits, outcomes and intervals')
