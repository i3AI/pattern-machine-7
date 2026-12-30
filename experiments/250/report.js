const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(rows[0].ring.models),gs=[1,32,33,64,65,96],f=x=>Math.abs(x)<1e-8?'0':x.toFixed(5)
options('world',W);options('item',rows.map(r=>r.seed));options('goal',gs);$('goal').value='2'
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],t=+$('state').value,i=+$('goal').value,actual=r.truth[i][t],oracle=r.oracle[i][t]
let offer=+$('offer').value/20,v=Math.max(...oracle)
let data=K.map(k=>{let m=r.models[k],q=m.price[i][t],a=m.earned[i][t];return [k,f(q),f(a),'AB'[m.cases[i].action[t]],offer>q?'Take':'Play',f(offer>q?offer:a)]})
$('demo').innerHTML='<p>Revealed names and rewards · '+r.support.map((v,j)=>(v+1)+' = '+r.labels[i][j]).join(', ')+'</p><svg width="100%" viewBox="0 0 580 295">'+[...K,'Oracle'].map((k,j)=>{let b=k==='Oracle'?v:r.models[k].price[i][t];return '<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="90" y="'+(j*32+4)+'" height="23" width="'+(420*b)+'" fill="#55b999"/><text x="520" y="'+(j*32+22)+'">'+b.toFixed(2)+'</text>'}).join('')+'<path d="M'+(90+420*offer)+' 0v290" stroke="#bb5832" stroke-width="3"/></svg>'+table(['Method','Prediction','Actual plan','First press','Choice','Expected payoff'],[...data,['Oracle',f(v),f(v),oracle[0]>=oracle[1]?'A':'B',offer>v?'Take':'Play',f(Math.max(v,offer))]])
$('stats').innerHTML=table(['Method','Loss','Mispricing','Buttons','Changed goals loss','Work','Stored','Pairs'],K.map(k=>{let m=rows.map(x=>x[w].models[k]),avg=fn=>m.reduce((s,v)=>s+fn(v),0)/m.length;return [k,...[v=>v.integrated,v=>v.valuation,v=>v.policy,v=>v.phases[1]].map(fn=>f(avg(fn))),...[v=>v.cost,v=>v.stored,v=>v.initialPairs+v.pairs].map(fn=>Math.round(avg(fn)))]}))
}
options('offer',Array.from({length:21},(_,i)=>(i/20).toFixed(2)));$('offer').value='14';$('offer').onchange=draw
function resetState(){let r=rows[+$('item').value][W[+$('world').value]];options('state',r.test.map(v=>v+1));draw()}
for(let k of ['world','item'])$(k).onchange=resetState;for(let id of ['goal','state'])$(id).onchange=draw;resetState()
