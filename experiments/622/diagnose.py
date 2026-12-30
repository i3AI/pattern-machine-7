"""Descriptive check of all stored versus displayed transformations, no scores used by learners.
Fixed before inspecting the run. First and last lives only, no population estimate.
"""
from run import *
def diagnose(k,mode):
    z,p,m,g=data(k,True)
    u=Context(z[0],mode)
    results=[]
    for t,x in enumerate(z[:-1]):
        if t>=19072:
            h=m[t,4:]
            matrix=np.linalg.solve(u.grams[h],u.crosses[h])
            choices=(x[h,None,None,None]@matrix).reshape(4,12,8)
        (pred,o,b,w),a=u.issue(t,x,z[t+1],p,m[t])
        if t>=19072:
            y=z[t+1,h,None]
            displayed=((o[h]-y)**2).mean(-1).min(-1)
            stored=((choices-y)**2).mean(-1).min(-1)
            results.append([displayed.mean(),np.minimum(displayed,stored).mean(),a.mean()])
    r=np.array(results)
    return [r[i-19072].mean(0).tolist() for i in g[:6]]
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        d=list(pool.map(diagnose,[0]*3+[11]*3,[0,1,2]*2))
    print(json.dumps(d))
    if (here/'results.json').exists():
        rows=json.load(open(here/'results.json'))
        for i,a in enumerate(d):
            cost=np.array(rows[1 if i<3 else 23]['cost'])[i%3,:6,2:]
            np.testing.assert_allclose(np.array(a)[:,[0,2]],cost)

