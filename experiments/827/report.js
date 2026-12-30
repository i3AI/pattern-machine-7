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
const names=["Full","Self","Probe","Immediate","Frozen","Random"],phases=["All rounds","Late · reversal","Late · new mapping","Late · return","Early · reversal","Early · new mapping","Early · return"]
options('scene',phases);options('sample',['First','Largest error for first model']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],s=a.choice[j]
let mse=(b,c)=>b.flat().reduce((u,x,h)=>u+(x-c.flat()[h])**2,0)/16
let saved=mse(a.shadow[j][s],a.truth[s])-mse(p[s],a.truth[s])
$('io').innerHTML='<p>Test round '+(a.i+1)+' · '+names[j]+' inspected stream '+(s+1)+(a.probe&&[0,2,3,4].includes(j)?' on a forced random draw':'')+'. The actual reduction in later error there was '+F(saved)+'. The two plots use separate scales.</p>'+signals([['Inspection scores',a.rank[j]],['Future squared errors by stream',p.map((b,h)=>mse(b,a.truth[h]))]])+table(['Stream','Input','Forecast four ticks later','Actual response'],p.flatMap((b,h)=>b.map((u,l)=>[h+1,V([0,1,2,3].map(x=>x==l?2:0)),V(u),V(a.truth[h][l]) ])))+'<details><summary>What the learner saw</summary>'+table(['Before inspection','Measured now'],a.observed[j].map((b,l)=>[V(a.prior[j][s][l]),V(b)]))+table(['View','Stream','Example input','Example output'],a.x.flatMap((c,t)=>c.flatMap((b,h)=>b.map((u,l)=>[t?'Later':'Now',h+1,V(u),V(a.y[t][h][l])]))))+table(['Model','Four current features'],a.m.map((b,h)=>[h+1,V(b)]))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Method','Persistent choice share'],avg(R.map(r=>r.hit[i])).map((x,h)=>[names[h],F(x)]))+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
