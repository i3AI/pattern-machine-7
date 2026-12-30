const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const keys=Object.keys(DATA.rows[0].device[0].models),f=x=>x.toFixed(3),name=k=>k[0].toUpperCase()+k.slice(1)
function draw(){
let r=DATA.rows[$('seed').value],t=r[$('world').value][$('task').value],i=+$('item').value,j=t.test[i]
$('demo').innerHTML='<p>Task '+$('task').value+' · sensor '+j+' · correct button '+t.target[i]+'. Gold marks this sensor. Each other square shows a tried sensor in the same learned group in teal or an untried peer in purple. Gray sensors are outside the group.</p><svg viewBox="0 0 580 80" width="100%">'+['first','repeat','smooth'].map((k,b)=>'<text x="0" y="'+(17+b*26)+'">'+name(k)+'</text>'+r.maps[k].map((g,n)=>'<rect x="'+(90+10*n)+'" y="'+(4+26*b)+'" width="9" height="16" fill="'+(n===j?'#d89000':g!==r.maps[k][j]?'#ddd':t.train.includes(n)?'#00776f':'#8951aa')+'"/>').join('')).join('')+'</svg>'+table(['Model','Second weight','P(1 preferred)','Choice'],keys.map(k=>{let m=t.models[k],p=m.pred[i];return [name(k),keys.indexOf(k)<3?'—':f(m.weight),f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>All inputs to the decision · group numbers are local to each map</summary>'+table(['Sensor','Button','Reward',...Object.keys(r.maps)],[...t.train,j].map((n,b)=>[n,t.actions[b]??'?',t.rewards[b]??'?',...Object.values(r.maps).map(g=>g[n])]))+'</details>'
}
$('stats').innerHTML=table(['Method','Device','Part'],keys.map((k,i)=>[name(k),...['device','part'].map(w=>['accuracy','reward','error','weight'].slice(0,i<3?3:4).map(m=>f(DATA.rows.flatMap(r=>r[w]).reduce((s,t)=>s+t.models[k][m],0)/640)).join(' / '))]))
for(let id of ['task','item']){$(id).value='0';$(id).oninput=draw}
$('world').onchange=$('seed').onchange=draw;draw()
