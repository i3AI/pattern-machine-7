const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['ring','stock','register','dial'],K=Object.keys(rows[0].ring.models),gs=[1,32,33,64,65,96],f=x=>Math.abs(x)<1e-8?'0':x.toFixed(5)
options('world',W);options('item',rows.map(r=>r.seed));options('goal',gs);$('goal').value='2'
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],t=+$('state').value,i=+$('goal').value,actual=r.truth[i][t],oracle=r.oracle[i][t]
let data=K.map(k=>{let e=r.models[k].cases[i];return [k,f(e.reward[t]),e.q[t].map(f).join(' / '),'AB'[e.action[t]],e.target[t].map(f).join(' / ')]})
$('demo').innerHTML='<p>Revealed names and rewards · '+r.support.map((v,j)=>(v+1)+' = '+r.labels[i][j]).join(', ')+'</p><svg width="100%" viewBox="0 0 580 100">'+['raw','joint','truth'].map((k,j)=>{let b=k==='truth'?actual:r.models[k].cases[i].reward[t];return '<text x="3" y="'+(j*32+22)+'">'+k+'</text><rect x="85" y="'+(j*32+4)+'" height="23" width="'+(420*b)+'" fill="#55b999"/><text x="520" y="'+(j*32+22)+'">'+b.toFixed(2)+'</text>'}).join('')+'</svg>'+table(['Method','Reward','Predicted A / B','Pick','Actual A / B'],[...data,['Oracle',actual,oracle.map(f).join(' / '),oracle[0]>=oracle[1]?'A':'B',oracle.map(f).join(' / ')]])
$('stats').innerHTML=table(['Method','Hidden error','Regret','Work','Stored','Pairs'],K.map(k=>{let m=rows.map(x=>x[w].models[k]),avg=fn=>m.reduce((s,v)=>s+fn(v),0)/m.length;return [k,f(avg(v=>v.mse)),f(avg(v=>v.regret.reduce((s,x)=>s+x,0)/3)),...[v=>v.cost,v=>v.stored,v=>v.initialPairs+v.pairs].map(fn=>Math.round(avg(fn)))]}))
}
function resetState(){let r=rows[+$('item').value][W[+$('world').value]];options('state',r.test.map(v=>v+1));draw()}
for(let k of ['world','item'])$(k).onchange=resetState;for(let id of ['goal','state'])$(id).onchange=draw;resetState()
