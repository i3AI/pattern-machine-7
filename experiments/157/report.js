const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(3),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].models)
function reset(){let r=DATA.rows[$('seed').value];options('item',r.test.slice(0,4));$('tick').max=r.x.length-1;$('tick').value=r.blocks[1].start;draw()}
function draw(){
let r=DATA.rows[$('seed').value],i=+$('item').value,j=+$('tick').value,m=r.models.switch,xx=b=>10+550*b/(r.x.length-1)
$('demo').innerHTML='<svg viewBox="0 0 580 128" width="100%"><path stroke="#bbb" d="M10 10H560M10 110H560"/>'+r.blocks.slice(1,3).map(b=>'<path d="M'+xx(b.start)+' 4v112" stroke="#d89000" stroke-width="3"/>').join('')+'<polyline stroke="#00776f" stroke-width="2" fill="none" points="'+m.weights.map((v,b)=>xx(b)+','+(110-100*v[0])).join(' ')+'"/><path d="M'+xx(j)+' 0v120" stroke="black"/></svg><p>Trial '+j+' · rule '+r.blocks.find(b=>j>=b.start&&j<b.start+b.count).kind+' · excluded name '+r.test[i]+' · preferred button '+r.target[j][i]+'.</p>'+table(['Method','Group counts','Timing weight','P(1 preferred)','Choice'],keys.map(k=>{let a=r.models[k],p=a.pred[j][i];return [name(k),a.maps.map(g=>new Set(g).size).join(' · '),k==='groups'?'—':f(a.weights[j][0]),f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>Previous feedback and passive stream</summary>'+table(['Trial','Name','Button','Reward'],r.x.slice(0,j).map((v,b)=>[b,v,r.actions[b],r.rewards[b]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('seed').onchange=reset;$('item').onchange=$('tick').oninput=draw;reset()
const mean=a=>a.reduce((s,v)=>s+v,0)/a.length
$('stats').innerHTML=table(['Method','Timing','Ending'],keys.map(k=>[name(k),...['timing','ending'].map(w=>[[0,'accuracy'],[1,'accuracy'],[1,'reward'],[1,'error']].map(([h,m])=>f(mean(DATA.rows.map(r=>mean(r.models[k].scores.filter((s,i)=>i&&r.blocks[i].kind===w).map(s=>s[h][m])))))).join(' / '))]))
