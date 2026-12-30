const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(4),name=k=>k.split('_').map(s=>s[0].toUpperCase()+s.slice(1)).join(' '),keys=Object.keys(DATA.rows[0].loss)
function get(){let r=DATA.rows[$('seed').value];return [r,r[$('world').value][$('task').value]]}
function reset(){options('item',get()[1].test);draw()}
function draw(){
let [r,t]=get(),i=+$('item').value,j=t.test[i],w=t.models.repeat_full.weights
$('demo').innerHTML='<p>Task '+$('task').value+' · name '+j+' · preferred button '+t.target[i]+'. Each Repeat Full row shows a map labeled by group count. The length shows total probability. Teal means keep, gold reverse and purple independent.</p><svg viewBox="0 0 560 '+(24*w.length)+'" width="100%">'+w.map((v,b)=>'<text x="0" y="'+(17+24*b)+'">'+new Set(r.maps.repeat[0][b]).size+'</text>'+v.map((p,h)=>'<rect x="'+(40+510*v.slice(0,h).reduce((s,x)=>s+x,0))+'" y="'+(3+b*24)+'" width="'+(510*p)+'" height="17" fill="'+['#00776f','#d89000','#86549f'][h]+'"/>').join('')).join('')+'</svg>'+table(['Method','Most likely map weight','Common rule weight','P(1 preferred)','Choice'],keys.map(k=>{let a=t.models[k],p=a.pred[i];return [name(k),f(a.top),f(a.mass),f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>Input trials and passive stream</summary>'+table(['Name','Button','Reward'],t.train.map((v,b)=>[v,t.actions[b],t.rewards[b]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Pooled error','Shared accuracy','Independent error'],keys.map(k=>[name(k),...[r=>r.loss[k],r=>r.mean.shared[k].accuracy,r=>r.mean.independent[k].risk].map(fn=>f(DATA.rows.reduce((s,r)=>s+fn(r),0)/20))]))
$('task').value='0';$('seed').onchange=$('world').onchange=$('task').oninput=reset;$('item').onchange=draw;reset()
