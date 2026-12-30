"""Online prediction with finite conditional counts and a delay selector."""
import json,math,random
from pathlib import Path
worlds=[(0,3),(1,4),(2,6),(3,3)]
lags=['1','2','3','4']
test=[(p,c) for p in range(12) for c in (0,1)]

def world(rng,d,v):
    def sample(n):
        return [(rng.randrange(12),int(rng.random()<.125)) for _ in range(n)]
    def pos(p,c,t):
        return (p+t+c*v*max(0,t-d))%12
    assert all(pos(0,0,t)!=pos(0,1,t) for t in [5,9])
    def fit(data,k,t):
        counts={}
        def key(p,c):
            return (p,c if k=='direct' else pos(p,c,int(k)))
        def prob(x):
            a=counts.get(x,[.5]*12)
            return [z/sum(a) for z in a]
        loss=0.
        for p,c in data:
            x=key(p,c)
            y=pos(p,c,t)
            loss-=math.log(prob(x)[y])
            counts.setdefault(x,[.5]*12)[y]+=1
        cases=[]
        for p,c in test:
            x=key(p,c)
            q=prob(x)
            y=pos(p,c,t)
            cases.append(dict(input=x,output=q,actual=y,ok=q.index(max(q))==y))
        return dict(loss=loss/len(data),examples=cases[:4],
                    paired=sum(a['ok'] and b['ok'] for a,b in zip(cases[::2],cases[1::2]))/12,
                    ordinary=sum(a['ok'] for a in cases[::2])/12,flash=sum(a['ok'] for a in cases[1::2])/12,
                    probability=sum(a['output'][a['actual']] for a in cases)/24)
    a=sample(512)
    select={k:fit(a,k,5) for k in lags}
    winner=min(lags,key=lambda k:select[k]['loss'])
    b=sample(256)
    transfer={k:fit(b,k,9) for k in lags+['direct']}
    score={k:m['paired'] for k,m in transfer.items()}
    random_lag=rng.choice(lags)
    return dict(d=d,v=v,select=select,transfer=transfer,winner=winner,random_lag=random_lag,
                regret=max(score[k] for k in lags)-score[winner],scores=dict(score,chosen=score[winner],random=score[random_lag]))

def run(seed):
    rng=random.Random(seed)
    w=[world(rng,*params) for params in worlds]
    scores={k:sum(a['scores'][k] for a in w)/4 for k in w[0]['scores']}
    return dict(seed=seed,worlds=w,best=max(scores[k] for k in lags),**scores)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(s) for s in range(240,260)],indent=2)+'\n')
