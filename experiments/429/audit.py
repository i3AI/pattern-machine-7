from run import *
from collections import Counter
R=json.load(open(here/'results.json'))
for r in R:
 l=np.array(r['log']);x,y,phase,label=stream(r['seed'],r['kind'],r['stationary'])
 assert np.array_equal(l[:,2],1+l[:,4].cumsum())
 parts=[l[phase==i] for i in range(2,12) if i!=3 or r['kind']=='text']
 s=np.stack([np.concatenate([p[q,9:] for p in parts]).mean(0) for q in [slice(1,4),slice(-8,None),slice(None),slice(None,1)]])
 e,t,u,_=s
 checks=[e[0]<=.95*e[3],u[0]<=.97*min(u[4],u[1]),t[0]<=1.05*t[5]+.005,l[-1,2]==len(set(label))]
 assert np.allclose(s,r['score']) and checks==r['checks'] and r['passes']==all(checks) and r['mix']==(u[0]<=.98*u[2]) and r['viable']==(e[5]<=.95*e[3])
 for i in np.flatnonzero(l[:,4]):
  a=x[i-3:i-1].reshape(-1,9);b=y[i-3:i-1].reshape(-1,8)
  w=np.linalg.solve(a.T@a+.512*np.eye(9),a.T@b)
  losses=((x[i-1:i+1]@w-y[i-1:i+1])**2).mean((1,2))/((y[i-1:i+1]**2).mean((1,2))+1e-9)
  assert min(l[i,5:7])>=.01 and np.isclose(l[i-1,8]-losses[0],l[i,5]) and np.isclose(l[i,8],losses[1])
 for v in r['examples']:
  weights=np.exp(-128*(np.array(v['old'])-min(v['old'])));i=v['t']
  assert np.allclose(v['alpha'],weights/weights.sum()) and np.allclose(np.dot(v['alpha'],v['experts']),v['pred'][0]) and np.allclose(v['target'],y[i,0]) and np.allclose(v['x'],x[i,0])
  assert np.allclose(v['pred'][2],v['experts'][np.argmin(v['old'])])
for start in range(0,80,20):
 rows=R[start:start+20];print(rows[0]['kind'],rows[0]['stationary'])
 print(Counter(r['count'] for r in rows),np.sum([r['checks'] for r in rows],0))
 print([sum(r[k] for r in rows) for k in ['passes','mix','viable']])
 a=np.array([r['score'] for r in rows]);print(a.mean(0).round(5));print(a[:,2].std(0).round(5))
 print([(r['seed'],r['count']) for r in rows if not r['correct']])
