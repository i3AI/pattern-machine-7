const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}


const R=DATA.rows,regions=['Changing groups · recovery','Original groups · return','Digit patches','Waves','Other vectors']
const avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const lives=Array.from({length:12},(_,i)=>'Life '+i)
options('life',lives)

options('region',[...regions,'Prose','Code'])
options('sample',['First','Largest penalty versus Uniform'])
const names=['Repeat','Last','Mean','Linear','Raw','Rank','Uniform','Prior','Hindsight']
function draw(){
let i=n('region'),r=R[n('life')],a=r.samples[2*i+n('sample')],j=a.targets[0],b=R.map(x=>x.cost[i])
$('io').innerHTML='<p>Interval '+a.i+' · targets '+a.targets.join(', ')+'. Scores below average the three targets. Rank uses negative past error. The other five scores predict the benefit. Higher is better.</p>'+table(['Method',...a.allowed.map(s=>'Site '+s),'Pick','Actual error'],a.pred.map((x,l)=>[names[l],...a.allowed.map(s=>F(avg(x)[s])),a.pick[l],F(a.loss[l])]))+table(['Target','Previous benefits (sites 0–7)','Mean previous reading','Actual next benefits'],a.targets.map((v,l)=>[v,V(a.prev[l]),V(a.raw[l]),V(a.target[l])]))+'<p>Repeat at target '+j+'. Self benefit is set to zero.</p>'+table(['Candidate','Weight','Predicted benefits'],a.opts.map((x,l)=>[l,F(a.weights[l]),V(x)]))+signals([['Repeat forecast for target '+j,a.pred[0][0]],['Actual benefit',a.target[0]]])+'<p>Each plot scales separately. Positive values are green. At the first step, target '+j+' saw '+V(a.x[j])+'. Prior forecast '+V(a.prior)+'. Correct reading '+V(a.y[j])+'.</p>'+table(['Early site','First reading','Corrected prediction at target '+j,'Full interval error across targets'],a.allowed.map((s,l)=>[s,V(a.y[s]),V(a.fore[l]),F(a.cost[l])]))
$('scores').innerHTML='<p>'+r.count[i]+' intervals in the selected life. Shared archive across lives.</p>'+table(['Method','Mean error','Repeat wins /12'],avg(b).map((x,l)=>[names[l],F(x),l?b.filter(v=>v[0]<v[l]).length:'—']))+table(['Life',...names],b.map((x,l)=>[l,...x.map(F)]))
}
for(let id of ['region','life','sample'])$(id).onchange=draw
draw()
