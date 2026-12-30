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
const names=['Select','Plastic','Joint','Shift','Recent','First','Local','Known']
options('scene',['Retrieval','Corrections']);options('sample',['Late A','First B','Late B','Back to A','A +64','Back to B','B +64','Worst return decision']);options('lag',['Plastic','Copy 1','Copy 2','First','Known']);options('region',['Late A','B onset','Late B','A return 0–31','A return 32–127','A return late','B return 0–31','B return 32–127','B return late','Both returns 32–127'].flatMap(v=>['All','Moved','Stationary','Regret'].map(h=>v+' · '+h)))
function draw(){
let d=R[n('seed')],a=d.data[n('sample')],j=n('lag'),i=n('region'),u=Math.floor(a.z[0]/4)
let plot='<svg viewBox="0 0 640 120" width="100%" role="img" aria-label="Working or saved map selected"><path d="M211 0V120M416 0V120M518 0V120" stroke="gray"/>'+[u,32].map((v,l)=>'<polyline stroke="'+['#008576','#b85c33'][l]+'" fill="none" points="'+d.log.map((b,t)=>(6+t/5)+','+(51+58*l-21*b[v])).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=(!n('scene')?plot+'<p>Receiver choice in green and joint choice in orange, each showing working map, first slot and second slot from low to high. Vertical lines show the changes.</p>':signals([['Weights for selected map',a.w[j]]]))+'<p>Block '+a.t+'. Receiver '+u+', symbol '+a.z[0]%4+', actual answer '+a.y[0]+'. Map selector only changes the witness table. Unfilled slots before block 1600 are inactive.</p>'+table(['Witness unit','Symbol','Answer','Local mean','Weight'],a.z.slice(1).map((z,h)=>[Math.floor(z/4),z%4,a.y[h+1],F(a.mu[h+1]),F(a.w[j][h])]))+table(['Method','Probability of +1','Target','Choice','Regret'],names.map((v,l)=>[v,F((a.p[l]+1)/2),+(a.y[0]>0),a.act[l],F(a.loss[l])]))+'<details><summary>All decision inputs</summary>'+table(['Weight','True',...names],a.goal.map((g,t)=>[F(g),a.truth[t],...a.allp.map(p=>F(p[t]))]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
