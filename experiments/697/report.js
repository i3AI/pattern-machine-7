const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Error','Local','Global','Raw','Indexed raw','Dense','Shift','Group','Known']
options('scene',['Eight witnesses','Partner only']);options('sample',['Changing','Invariant','Largest Error loss']);options('lag',names);options('region',['Eight','Partner only'].flatMap(v=>['Brier','Regret','Changing Brier','Invariant Brier'].map(h=>v+' · '+h)))
function draw(){
let d=R[n('seed')],a=d.data[n('scene')][n('sample')],j=n('lag'),i=n('region')
$('io').innerHTML='<p>Measured weights from each witness for '+names[j]+'. Positive links in green, negative links in orange. Row numbers encode the unit number times four plus the symbol number.</p>'+signals([['Links',a.w[j]],['Incoming prediction errors',a.e[j]]])+table(['Witness row','Answer','Local prediction','Link','Error used'],a.z.slice(1).map((z,t)=>[z,a.y[t+1],F(a.mu[t+1]),F(a.w[j][t]),F(a.e[j][t])]))+'<p>Receiver row '+a.z[0]+' predicted '+F(a.mu[0])+' on a −1 to +1 scale before corrections. Actual answer '+a.y[0]+'. Shift takes its errors from a different scene.</p>'+table(['Method','Probability of +1','Target','Choice','Regret'],names.map((v,l)=>[v,F(a.p[l]),+(a.y[0]>0),a.act[l],F(a.loss[l])]))+'<details><summary>All 16 decision inputs for the selected method</summary>'+table(['Weight','Forecast sign mean','True answer'],a.goal.map((g,t)=>[F(g),F(a.allp[j][t]),a.truth[t]]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
