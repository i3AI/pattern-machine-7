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

const names=['Local','Exact','Broken','Frozen','Pool','Direct','Fixed projection'],hs=['12 sensors','48 sensors']
options('scene',hs);options('sample',['First held out','Largest lost reward for Local']);options('lag',names)
options('region',hs.flatMap(v=>['Withheld regret','Withheld effect error','Overall regret','Overall effect error','Early fast error','Late fast error','Test fast error'].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[n('sample')],i=n('region'),j=n('lag'),w=a.x.length/3
$('io').innerHTML='<p>Block '+a.t+', tick '+a.j+'. The six goal weights and effects refer to three outputs at 2 ticks, then three at 8 ticks. Each plot has its own scale.</p>'+signals([['Current sensors',a.x.slice(0,w)],['Short average',a.x.slice(w,2*w)],['Long average',a.x.slice(2*w)],[names[j]+' · reader input',a.z[j]],['Goal',a.goal],['Actual action effects',a.D],[names[j]+' · predicted effects',a.p[j].slice(2)]])+table(['Method','Fast predictions','Effect predictions','Action','Regret'],[['True',V(a.y.slice(0,2)),V(a.D),a.D.reduce((s,v,l)=>s+v*a.goal[l],0)>0?1:-1,0],...names.map((v,l)=>[v,V(a.p[l].slice(0,2)),V(a.p[l].slice(2)),a.pick[l],F(a.loss[l])])])+'<details><summary>All reader inputs and noisy targets</summary><p>Random test action '+a.action+'. Observed training-style targets '+V(a.y)+'. The first two are actual future sensors. The last six contain overlapping effects and noise. We score action value against true effects.</p>'+table(['Model','Reader input'],a.z.map((z,l)=>[names[l],V(z)]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World','Withheld count','Always +1 regret','Fast zero error',...names],values.map((v,l)=>{let u=R[l].data[Math.floor(i/7)];return [l,u.count,F(u.constant),F(u.zero),...v.map(F)]}))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
