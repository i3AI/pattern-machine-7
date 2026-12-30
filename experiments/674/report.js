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

const names=['Odds','Present','Prior','Half','Earlier','Current','Precision','Always +1'],hs=['24 inputs','64 inputs']
options('scene',hs);options('sample',['First','Largest lost reward for Odds']);options('lag',names)
options('region',hs.flatMap(v=>['All events','Two ticks','32 ticks','Changed','Stable','32 ticks · changed','Two ticks · changed'].flatMap(s=>['Regret','Effect error','Probability error'].map(h=>v+' · '+s+' · '+h))))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[n('sample')],i=n('region'),b=Math.floor(i%21/3),o=a.io
$('io').innerHTML='<p>Block '+a.t+', event '+a.i+', goal '+a.g+'. Current evidence covers '+(a.full?32:2)+' ticks. Each plot has its own scale.</p>'+signals([['Current input',a.ar],['Previous window',a.at],['Goal weights',a.goal],['Actual effect',a.D],[names[n('lag')]+' prediction',a.P[n('lag')]]])+table(['Method','High probability','Predicted effect','Choice','Regret'],names.map((v,j)=>[v,j<5?F(a.prob[j]):'—',j===7?'—':V(a.P[j]),a.act[j],F(a.loss[j])]))+'<p>Selected reading '+F(a.bank[d.pick])+'. Bins for present, previous and earlier scores are '+a.bins.join(', ')+'. The two learned effect vectors are '+V(d.means[0])+' and '+V(d.means[1])+'. Direct predictions from present and prior inputs are '+V(a.direct)+' and '+V(a.prior)+'.</p>'+table(['Ticks','Current error','Prior error','Current weight','Privileged weight'],d.err.map((v,j)=>[j?32:2,...v.map(F),F(d.weights[0][j]),F(d.weights[1][j])]))+'<details><summary>Shared network · full window after the decision</summary><p>Last sensor input '+V(a.x)+'. Message '+V(o.z)+'. Slow reader input '+V(o.a)+'. Prediction '+F(o.slow)+' and target '+F(a.bank[d.pick])+'. Present A and B '+V(a.current)+'. Forecasts show A and B at 2 and 8 ticks. Frozen holds the temporal map fixed at evaluation, Stale reads it with an earlier pairing and Raw works on sensors.</p>'+table(['Path','Present','Forecast','Actual'],o.fast.slice(0,5).map((q,h)=>[['Aligned','Direct','Frozen','Stale','Raw'][h],h===1?'—':V(o.now[h]),V(q),V(a.target)]))+table(['Temporal input','Delay','Prediction','Actual'],[0,1].flatMap(h=>[0,1].map(l=>[h?'Sensors':'Message',[2,8][l],V(o.latent[h][l]),V((h?a.future:o.truth)[l])])) )+'</details>'
let size=i%3===2?5:8,values=R.map(x=>x.cost[i].slice(0,size))
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names.slice(0,size))+table(['World','Events',...names.slice(0,size)],values.map((v,j)=>[j,R[j].data[Math.floor(i/21)].count[b],...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
