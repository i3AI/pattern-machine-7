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

const names=['Local','Global','One','Taught','Identity','Scrambled','Level']
options('scene',['Chosen map','Channel estimates']);options('sample',['First','Last','Worst Local decision']);options('lag',Array.from({length:14},(_,i)=>'Channel '+i));options('region',['All','First four','Ticks 4–15','16 and later','Signal','Writing'].flatMap(u=>['Missing','Future','Regret'].map(h=>u+' · '+h)))
function draw(){
let k=n('seed'),s=n('scene'),a=R[k].data[n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Tick '+a.t+', stream '+a.i+', goal '+a.j+'. Readings come from channels '+a.x.join(' and ')+'. Noisy values '+V(a.y)+', conditions '+a.h.join(' and ')+'. Clean checks arrive after prediction. Each chart uses its own scale.</p>'+signals([['Actual now',a.actual],['Local estimate now',a.p[0]],['Actual next tick',a.next],['Decision weights',a.goal]])+table(['Method','Now '+j,'Target','Next '+j,'Target','Choice','Regret'],names.map((name,l)=>[name,F(a.p[l][j]),F(a.actual[j]),F(a.f[l][j]),F(a.next[j]),a.action[l],F(a.loss[l])]))+'<details><summary>All channel forecasts</summary>'+table(['Method','Current','Next'],names.map((v,l)=>[v,V(a.p[l]),V(a.f[l])]))+'</details>'
let d=R[k]
if(!s)$('io').innerHTML='<p>Stream zero during frozen evaluation. Green is the probability of map 1. Orange shows the actual stream (low for Signal). Map numbers are arbitrary. The examples below may come from another stream.</p><svg role="img" aria-label="Map use and stream changes" viewBox="0 0 910 130" width="100%">'+[d.domain,d.route].map((v,l)=>'<polyline fill="none" stroke="'+['#b85c33','#008576'][l]+'" stroke-width="2" points="'+v.map((x,t)=>(t+5)+','+(110-95*x)).join(' ')+'"/>').join('')+'</svg>'+$('io').innerHTML
$('io').innerHTML+=table(['Method','Weight on second map'],names.map((v,j)=>[v,j===2?'–':F(a.use[j])]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
