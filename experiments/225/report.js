const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),sites=Array.from({length:32},(_,i)=>i+1),f=x=>x.toFixed(5)
options('item',rows.map(r=>r.seed));options('model',K)
for(let k of ['a','b','t'])options(k,sites)
$('a').value='8';$('b').value='15';$('t').value='11'
function draw(){
let r=rows[+$('item').value],idx=k=>r.order.indexOf(+$ (k).value),a=idx('a'),b=idx('b'),t=idx('t'),m=r.models[K[+$('model').value]]
if(a===b){$('b').value=String((+$('a').value+1)%32);b=idx('b')}
let y=sites.map((_,j)=>r.truth[a][r.order.indexOf(j)]),p=sites.map((_,j)=>m.pred[a][r.order.indexOf(j)]),s=125/Math.max(...y,...p,...p.map(v=>-v*3))
function line(k,P){let x=P[a][t],z=P[b][t],pick=x>=z;return [k,f(x),f(z),pick?'A':'B',f(Math.max(r.truth[a][t],r.truth[b][t])-r.truth[pick?a:b][t])]}
$('demo').innerHTML='<svg width="100%" viewBox="0 0 800 214"><rect x="'+(25*r.order[t])+'" width="25" height="190" fill="#ffdc8a"/>'+y.map((v,j)=>'<rect fill="#74cbb8" x="'+(25*j+2)+'" y="'+(145-s*v)+'" width="21" height="'+(s*v)+'"/><text x="'+(25*j+12)+'" y="207" font-size="12" text-anchor="middle">'+(j+1)+'</text>').join('')+'<polyline fill="none" stroke="#173751" stroke-width="3" points="'+p.map((v,j)=>[25*j+12,145-s*v].join(',')).join(' ')+'"/></svg><p>Repeat’s eight first outputs for A · '+r.lower[a].map(f).join(' / ')+'<br>Three higher outputs · '+r.models.repeat.code[a].map(f).join(' / ')+'</p>'+table(['Predictor','A','B','Pick','Lost warmth'],[line('Truth',r.truth),...K.map(k=>line(k,r.models[k].pred))])
}
$('stats').innerHTML=table(['Method','Relative error','Regret','Future error'],K.map(k=>[k,...['err','regret','mse'].map(c=>f(rows.reduce((s,r)=>s+r.models[k][c],0)/rows.length))]))
for(let id of ['item','a','b','t','model'])$(id).onchange=draw;draw()
