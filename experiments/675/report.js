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

const names=['Conflict','Uncertain','Random','Blend','Short','Long','Always +1'],hs=['24 inputs','64 inputs']
options('scene',hs);options('sample',['First','Largest lost reward for Conflict']);options('lag',names.slice(0,6))
options('region',hs.flatMap(v=>['All events','Changed','Stable'].flatMap(s=>['Regret','Effect error','Probability error','Fraction extended'].map(h=>v+' · '+s+' · '+h))))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[n('sample')],i=n('region'),b=Math.floor(i%12/4),o=a.io
let choices='<svg role="img" aria-label="All 256 sensing decisions" viewBox="0 0 640 172" width="100%">'+d.ask.map((row,j)=>'<rect x="'+(20*(j%32))+'" y="'+(21*Math.floor(j/32)+2)+'" width="16" height="15" fill="'+(row[n('lag')]?'#008576':'#ccd8df')+'" stroke="'+(d.change[j]?'#ba4c15':'none')+'" stroke-width="3"><title>Event '+j+' · '+(row[n('lag')]?'32':'2')+' ticks</title></rect>').join('')+'</svg>'
$('io').innerHTML='<p>Each row shows 32 events from left to right. Green means a longer look. Orange outlines mark a change in the strongest setting. Select a method to compare requests.</p>'+choices+'<p>Recorded decision at block '+a.t+', event '+a.i+', goal '+a.g+'. Bars use separate scales.</p>'+signals([['Two tick input',a.ar],['Full input',o.a],['Goal weights',a.goal],['Actual effect',a.D]])+table(['Method','Ticks','High probability','Predicted effect','Choice','Regret'],names.map((v,j)=>[v,j===6?'—':a.ask[j]?32:2,j===6?'—':F(a.prob[j]),j===6?'—':V(a.P[j]),a.act[j],F(a.loss[j])]))+'<p>Selected reading '+F(a.bank[d.pick])+'. Short, long and previous bin numbers are '+a.bins.join(', ')+'. The learned effect vectors are '+V(d.means[0])+' and '+V(d.means[1])+'.</p>'+'<details><summary>Shared network · full window after the decision</summary><p>Last sensor input '+V(a.x)+'. Message '+V(o.z)+'. Slow reader input '+V(o.a)+'. Prediction '+F(o.slow)+' and target '+F(a.bank[d.pick])+'. Present A and B '+V(a.current)+'. Forecasts show A and B at 2 and 8 ticks. Frozen holds the temporal map fixed at evaluation, Stale reads it with an earlier pairing and Raw works on sensors.</p>'+table(['Path','Present','Forecast','Actual'],o.fast.slice(0,5).map((q,h)=>[['Aligned','Direct','Frozen','Stale','Raw'][h],h===1?'—':V(o.now[h]),V(q),V(a.target)]))+table(['Temporal input','Delay','Prediction','Actual'],[0,1].flatMap(h=>[0,1].map(l=>[h?'Sensors':'Message',[2,8][l],V(o.latent[h][l]),V((h?a.future:o.truth)[l])])) )+'</details>'
let size=i%4>=2?6:7,values=R.map(x=>x.cost[i].slice(0,size))
$('scores').innerHTML=(i%4===3?table(['Method','Fraction'],avg(values).map((v,l)=>[names[l],F(v)])):compare(avg(values),DATA.stats[i],names.slice(0,size)))+table(['World','Events',...names.slice(0,size)],values.map((v,j)=>[j,R[j].data[Math.floor(i/12)].count[b],...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
