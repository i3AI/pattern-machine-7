const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(3),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].mean.reverse)
function draw(){
let r=DATA.rows[$('seed').value],t=r[$('world').value][$('task').value],i=+$('item').value,j=t.test[i],n=+$('n').value
function top(k){let w=t[n][k].weights;return k==='oracle'?t.oracle:r.maps[k][w.indexOf(Math.max(...w))]}
$('demo').innerHTML='<p>Task '+$('task').value+' · name '+j+' · correct button '+t.target[i]+'. Each row shows the most probable map. Gold marks the test name. Teal marks trained peers and purple marks other unseen peers.</p><svg viewBox="0 0 560 105" width="100%">'+['movement','timing','joint','oracle'].map((k,b)=>{let g=top(k);return '<text x="0" y="'+(17+25*b)+'">'+name(k)+'</text>'+g.map((v,h)=>'<rect x="'+(100+h*7)+'" y="'+(4+b*25)+'" width="6" height="16" fill="'+(h===j?'#d89000':v!==g[j]?'#ddd':t.train.includes(h)?'#00776f':'#86549f')+'"/>').join('')}).join('')+'</svg>'+table(['Method','Trained peers in top map','P(1 preferred)','Choice'],keys.map(k=>{let g=top(k),p=t[n][k].pred[i];return [name(k),t.train.filter(h=>g[h]===g[j]).length,f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>Button inputs and passive stream</summary>'+table(['Name','Button','Reward'],t.actions.slice(0,n).map((v,b)=>[t.train[b%32],v,t.rewards[b]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Simple','Reversal'],keys.map(k=>[name(k),...['simple','reverse'].map(w=>['32','128'].map(n=>f(DATA.rows.flatMap(r=>r[w]).reduce((s,t)=>s+t[n][k].accuracy,0)/640)).join(' / '))]))
for(let id of ['item','task']){$(id).value='0';$(id).oninput=draw}
$('seed').onchange=$('world').onchange=$('n').onchange=draw;draw()
