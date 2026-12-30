import numpy as np,json
R=json.load(open('results.json'));counts=[]
for r in R:
 l=np.array(r['log']);s=((l[:,2:].reshape(-1,9,2)-l[:,None,:2])**2).mean(0)
 gates=np.all(s[3]<=.7*s[8]) & np.all((s<=.7*s[8])&(s<=.2*s[8]+.8*s[3]),1)
 assert np.allclose(r['score'],s) and list(gates)==r['gates'] and gates[0]==r['passes'] and (s[0].sum()<=.9*s[1].sum())==r['beats']
 assert np.array_equal(np.argsort(-np.array(r['values']))[:12],r['ids'][0])
 cross=(np.array(r['order'])[np.array(r['pairs'])]<4).sum(1)==1
 assert np.array_equal(cross,r['cross'])
 counts.append([cross[k].sum() for k in r['ids']])
 for j in range(2):
  for z in r['links'][j]:
   assert np.allclose((np.array(z['input'])-z['mean'])@z['weights']+z['bias'],z['pred'])
  for e in r['examples']:
   assert np.allclose(np.r_[e['target'],np.ravel(e['pred'])],l[e['t']-10240])
   for k,(v,w) in enumerate(zip(e['inputs'][j],r['weights'][j])):
    assert np.isclose(np.dot(v,w),e['pred'][k][j])
    if k<4:
     z=r['links'][j][k];m,b=r['projections'][k]
     a=np.array(e['avg'][0])[r['ids'][k]] if k<3 else np.array(e['avg'][1])
     assert np.allclose((a-m)@b,e['private'][k])
     assert np.isclose(v[1],v[0]*((np.array(e['private'][k])-z['mean'])@z['direction']))
for key in ['passes','random','dense','beats','viable']:print(key,sum(r[key] for r in R),[r['seed'] for r in R if not r[key]])
x=np.array([r['score'] for r in R]);print(np.mean(counts,0),np.sum([r['gates'] for r in R],0),x.mean(0),x.sum(2).std(0))
