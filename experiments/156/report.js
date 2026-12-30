const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('task',[5,4,3,2,1])
const f=x=>x.toFixed(3),name=k=>k==='jump'?'JumpPower':k[0].toUpperCase()+k.slice(1),keys=[...Object.keys(DATA.rows[0].variable.mean),'individual']
function draw(){
let r=DATA.rows[$('seed').value][$('world').value],t=r.tasks[$('task').value].example,i=+$('item').value,b=4096+(+$('tick').value),j=r.stream[b]
$('demo').innerHTML='<p>Display starting at tick '+b+'. Gold marks a repeat of the preceding name. The first square is the current name.</p><svg viewBox="0 0 580 44" width="100%">'+r.stream.slice(b,b+14).map((v,n)=>'<rect x="'+41*n+'" y="2" width="39" height="38" rx="5" fill="'+(n&&v===r.stream[b+n-1]?'#ffcc72':'#d4ebe6')+'"/><text x="'+(20+41*n)+'" y="27" text-anchor="middle">'+v+'</text>').join('')+'</svg><p>Name '+j+' → '+r.stream[b+1]+' · true repeat chance '+f(r.true[j])+'. Button task name '+t.test[i]+' · correct button '+t.target[i]+'.</p>'+table(['Model','Repeats / trials','Forecast repeat','P(1 preferred)','Choice'],keys.map(k=>{let a=r.timing[k],p=t.models[k]?.pred[i];return [name(k),a?a.hits[j]+' / '+a.n[j]:'—',a?f(a.pred[j]):'—',p==null?'—':f(p),p==null?'—':Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>All button inputs and observed names</summary>'+table(['Name','Action','Reward'],t.train.map((v,z)=>[v,t.a[z],t.reward[z]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Method','Uniform','Variable'],keys.map(k=>[name(k),...['uniform','variable'].map(w=>['accuracy','groups','error','observed'].map(m=>{let v=DATA.rows.map(z=>m==='accuracy'?z[w].mean[k]:z[w].timing[k]?.[m]);return v[0]==null?'—':(v.reduce((x,y)=>x+y,0)/20).toFixed(4)}).join(' / '))]))
for(let id of ['item','tick']){$(id).value='0';$(id).oninput=draw}
$('seed').onchange=$('world').onchange=$('task').onchange=draw;draw()
