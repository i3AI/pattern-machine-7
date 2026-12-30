import numpy as np,json
R=json.load(open('results.json'))
for r in R:
 l=np.array(r['log']);s=((l[:,4:].reshape(-1,5,4)-l[:,None,:4])**2).mean(0)
 gates=np.all(s[3]<=.7*s[4]) & np.all((s<=.7*s[4])&(s<=.2*s[4]+.8*s[3]),1)
 assert np.allclose(r['score'],s) and list(gates)==r['gates'] and gates[0]==r['passes'] and (s[0].sum()<=.85*s[1].sum())==r['beats'] and (s[0].sum()<=.9*s[2].sum())==r['flat']
 true=np.array(r['order'])//8;found=np.array(r['labels'][0])
 exact=all(len(set(true[found==i]))==1 for i in [0,1])
 assert exact==r['exact'] and r['routed']==(exact and all((true[found==r['picks'][j][0]]==j//2).all() for j in range(4)))
 for j in range(4):
  for k,row in enumerate(r['links'][j]):
   assert r['picks'][j][k]==np.argmin([a['loss'] for a in row])
   for z in row:assert np.allclose((np.array(z['input'])-z['mean'])@z['weights']+z['bias'],z['pred'])
  for e in r['examples']:
   assert np.allclose(np.r_[e['target'],np.ravel(e['pred'])],l[e['t']-10240])
   for k,(v,w) in enumerate(zip(e['inputs'][j],r['weights'][j])):
    assert np.isclose(np.dot(v,w),e['pred'][k][j])
    if k<4:
     q=r['picks'][j][k];z=r['links'][j][k][q];ids,m,b=r['projections'][k][q]
     h=(np.array(e['avg'])[ids]-m)@b if ids else np.zeros(2)
     assert np.isclose(v[1],v[0]*((h-z['mean'])@z['direction']))
for key in ['passes','exact','routed','beats','flat','viable']:print(key,sum(r[key] for r in R),[r['seed'] for r in R if not r[key]])
x=np.array([r['score'] for r in R]);print(np.sum([r['gates'] for r in R],0),x.mean(0),x.sum(2).std(0))
for r in R:
 if not r['passes'] or not r['routed']:print(r['seed'],sum(r['labels'][0]),r['picks'],np.round(r['score'][0],3))
for a,b in zip(json.load(open('initial.json')),R):
 assert all(a[k]==b[k] for k in a if k not in ['exact','routed'])
