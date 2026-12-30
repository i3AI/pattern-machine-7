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

const names=['Cross','Persistence','Surprise','Random','No return','Informed'],hs=['24 inputs','64 inputs']
options('scene',hs);options('sample',['First','Worst signed error for Cross']);options('lag',['Visit 5','Visit 6','Unseen pair']);$('lag').value='2'
options('region',hs.flatMap(v=>['Unseen pair','End visit 5','End visit 6'].flatMap(s=>['Signed pulse','Aligned A','Aligned B','Direct A','Direct B','Chosen outcome'].map(h=>v+' · '+s+' · '+h))))
function draw(){
let k=n('seed'),s=n('scene'),d=R[k].data[s],a=d.cases[2*n('lag')+n('sample')],i=n('region'),b=i%6
$('io').innerHTML='<p>World '+k+' · measured scores for the 12 channels, ordered by sensor number from 0. Each bar plot has its own scale. The planted channel is '+d.order.indexOf(0)+'.</p>'+signals([['Cross',d.rank[0]],['Persistence',d.rank[1]],['Surprise',d.rank[2]]])+'<p>Block '+a.t+', tick '+a.j+'. Slow answers use the event containing this tick. Signed predictions are for four ticks ahead.</p>'+signals([['Fast sensor input',a.x],['Event outcomes',a.bank]])+table(['Method','Channel','Slow forecast','Answer','Signed forecast','Answer'],[...a.io.map((v,j)=>[names[j],d.picks[j],F(v.slow),F(a.bank[d.picks[j]]),F(v.probe),F(a.q)]),['Raw','—','—','—',F(a.raw),F(a.q)]])+'<details><summary>All fast messages, inputs and forecasts</summary><p>Forecast order is A at 2 and 8 ticks then B at 2 and 8 ticks. The slow input is the mean of each squared message value in the first 32 ticks, plus a constant.</p>'+table(['Method','Message','Slow input','Aligned','Direct'],[['Actual','—','—',V(a.target),V(a.target)],...a.io.map((v,j)=>[names[j],V(v.z),V(v.a),V(v.fast[0]),V(v.fast[1])])])+a.io.map((v,j)=>'<h4>'+names[j]+' · auxiliary paths</h4><p>Aligned and Stale use the message. Frozen holds the temporal map from block 512. Raw uses sensor values. Current A and B are '+V(a.current)+'.</p>'+table(['Path','Present','Forecast','Correct'],[0,2,3,4].map((l,h)=>[['Aligned','Frozen','Stale','Raw'][h],V(v.now[l]),V(v.fast[l]),V(a.target)]))+table(['Temporal input','Delay','Prediction','Correct'],[0,1].flatMap(h=>[0,1].map(l=>[h?'Sensors':'Message',[2,8][l],V(v.latent[h][l]),V((h?a.future:v.truth)[l])])))).join('')+'</details>'
let values=R.map(x=>x.cost[i]),labels=b===5?names:[...names,b===0?'Raw':'Zero'],trim=x=>x.slice(0,labels.length)
$('scores').innerHTML=(b===5?'<p>Targets differ across methods. Compare each to its own answers only.</p>'+table(['Method','Error'],avg(values).slice(0,6).map((v,j)=>[names[j],F(v)])):compare(avg(values),DATA.stats[i],labels))+table(['World',...labels],values.map((v,j)=>[j,...trim(v).map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
