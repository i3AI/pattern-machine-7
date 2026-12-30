from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(x,y):np.testing.assert_allclose(x,y,atol=1e-11,rtol=1e-9)
for key,v in estimate(rows).items():check(v,s[key])
for r in rows:
    B,w,last,a,obs,truth,q,ids,hits=world(r['seed'],r['d'])
    check(B@B.swapaxes(1,2),np.repeat(np.eye(4)[None],5,0))
    check(a,r['acts']);check(hits,r['hits'])
    for b,m in enumerate(masks):
        altered=obs.copy();altered[:,~m]+=1000
        events=list(track(B,w,last,m,a,altered[:,m]))
        out=np.stack([e[0] for e in events])
        err=out[:,:,~m]-truth[:,None,~m]
        v=np.stack([(err**2).mean(2),np.einsum('ijk,ik->ij',err,q[:,~m])**2],1)
        check(v,r['values'][b])
        check(np.vstack([v[:16].mean(0),v[96:].mean(0)]),r['cost'][4*b:4*b+4])
        for e in r['samples'][3*b:3*b+3]:
            t=e['t']
            check(e['target'],truth[t].reshape(28,28));check(e['out'],out[t].reshape(12,28,28))
            check(e['x'],(obs[t]*m).reshape(28,28));check(e['q'],q[t].reshape(28,28))
            for j,H in enumerate(B):
                A=H[:,m].T
                pre=np.array(e['prior'][j])
                check(pre@H,out[t,5+j])
                X=np.vstack([A,np.sqrt(.05)*np.eye(4)])
                corrected=np.linalg.lstsq(X,np.r_[obs[t,m],np.sqrt(.05)*pre],rcond=None)[0]
                check(corrected,e['post'][j]);check(corrected@H,out[t,j])
print('All masked trajectories, practice, 720 independent fits, both outcomes and estimates verified')

