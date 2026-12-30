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

const names=['Effect','Passive','Random','No return','Informed','Raw','Privileged','Always +1'],hs=['24 inputs','64 inputs']
options('scene',hs);options('sample',['First','Largest missed reward for Effect'])
options('lag',Array.from({length:64},(_,i)=>'Goal '+i))
options('region',hs.flatMap(v=>['Regret','Effect error','Aligned A','Aligned B','Direct A','Direct B','Chosen outcome'].map(h=>v+' · '+h)))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[n('sample')],i=n('region'),b=i%7
$('io').innerHTML='<p>Regret over all test events for goal '+n('lag')+'. Lower bars are better.</p>'+signals([['Methods in table order',d.bygoal.map(row=>row[n('lag')])]])+table(['Method','Channel','Goal regret'],names.map((v,j)=>[v,d.picks[j]??'—',F(d.bygoal[j][n('lag')])]))+'<h3>Two recorded decisions</h3><p>The case selector shows individual decisions independently of the goal selector. Block '+a.t+', event '+a.i+', goal '+a.g+'. A positive weighted sum favors +1. Each plot has its own scale.</p>'+signals([['Goal weights',a.goal],['True action effect',a.D],['Effect prediction',a.P[0]]])+table(['Method','Predicted effect','Choice','Regret'],names.map((v,j)=>[v,j===7?'—':V(a.P[j]),a.act[j],F(a.loss[j])]))+'<details><summary>Selection scores and inputs to decision models</summary>'+signals([['Effect scores by channel',d.rank[0]],['Passive scores',d.rank[1]],['Raw input',a.ar],['Privileged input',a.at]])+table(['Method','Decision input','Slow forecast','Answer'],a.io.map((v,j)=>[names[j],V(v.a),F(v.slow),F(a.bank[d.picks[j]])]))+'</details><details><summary>Fast forecasts at the end of the observed window</summary><p>Order is A at 2 and 8 ticks, then B at 2 and 8. The correct horizontal values now are '+V(a.current)+'. Sensor values are '+V(a.x)+'. Frozen holds the transition map at evaluation. Stale pairs answers with earlier messages. Raw uses sensor values.</p>'+a.io.map((v,j)=>'<h4>'+names[j]+'</h4><p>Message '+V(v.z)+'</p>'+table(['Path','Present','Forecast','Actual'],v.fast.slice(0,5).map((q,h)=>[['Aligned','Direct','Frozen','Stale','Raw'][h],h===1?'—':V(v.now[h]),V(q),V(a.target)]))+table(['Temporal input','Delay','Prediction','Actual'],[0,1].flatMap(h=>[0,1].map(l=>[h?'Sensors':'Message',[2,8][l],V(v.latent[h][l]),V((h?a.future:v.truth)[l])])))).join('')+'</details>'
let values=R.map(x=>x.cost[i]),keep=b<2?[0,1,2,3,4,5,6,7]:b===6?[0,1,2,3,4]:[0,1,2,3,4,7],pick=x=>keep.map(j=>x[j]),labels=pick(names)
if(b>=2&&b<6)labels[5]='Zero'
$('scores').innerHTML=(b===6?'<p>Slow targets vary across methods. Compare each to its own answers only.</p>':compare(pick(avg(values)),pick(DATA.stats[i]),labels))+table(['World',...labels],values.map((v,j)=>[j,...pick(v).map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
