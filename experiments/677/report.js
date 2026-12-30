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

const names=['Near','Global','Far','Exact','Fixed','Rescaled'],hs=['4 senders','32 senders']
options('scene',hs);$('scene').value='1';options('sample',['First','Worst Near decision']);options('lag',Array.from({length:32},(_,i)=>'Edge '+i))
options('region',[...hs.flatMap(v=>['Regret','Effect error','Noisy forecast error'].map(h=>v+' · '+h)),'Change in regret · 32 minus 4']);$('region').value='3'
function draw(){
let k=n('seed'),s=n('scene'),a=R[k].data[s].cases[n('sample')],i=n('region'),N=a.x.length,j=n('lag')%N,b=(j+1)%N
let point=l=>[155+122*Math.cos(l*2*Math.PI/N),155+122*Math.sin(l*2*Math.PI/N)]
let ring='<svg role="img" aria-label="Selected edge and adjacent senders" viewBox="0 0 310 310" width="310">'+a.x.map((_,l)=>'<path d="M'+point(l).join(' ')+' L'+point(l+1).join(' ')+'" stroke="'+(l===j?'#ce5926':'#758ba0')+'" stroke-width="5"/>').join('')+a.x.map((_,l)=>{let [x,y]=point(l);return '<circle cx="'+x+'" cy="'+y+'" r="10" fill="'+([j,b].includes(l)?'#ce5926':'#18565c')+'"/><text x="'+x+'" y="'+(y+3)+'" text-anchor="middle" font-size="9" fill="white">'+l+'</text>'}).join('')+'</svg>'
$('io').innerHTML=ring+'<p>Wiring schematic. The orange reader connects '+j+' to '+b+'. Edge numbers wrap around the smaller ring. Block '+a.t+', tick '+a.j+', goal '+a.g+'. Each input has eight current values and two sets of running averages. Plots have independent scales.</p>'+signals([['Sender '+j,a.x[j]],['Sender '+b,a.x[b]],['True effects at 2 and 8 ticks',a.truth[j]],['Noisy training-style answers',a.target[j]]])+table(['Method','Two messages','Two predictions','Common choice','Regret'],names.map((v,l)=>[v,V(a.v[l][j]),V(a.p[l][j]),a.act[l],F(a.loss[l])]))+'<details><summary>All goal weights and forecasts</summary>'+table(['Edge','Weights','True effects',...names],a.goal.map((v,l)=>[l,V(v),V(a.truth[l]),...a.p.map(z=>V(z[l]))]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
