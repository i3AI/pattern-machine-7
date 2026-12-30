const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))

options('pair',Array.from({length:16},(_,i)=>'Option '+(i+1)))
function listen(){for(let id of ['seed','sample','pair','reference','metric'])$(id).onchange=draw;draw()}
const mixed=false,names=mixed?['Learn','Axes','Whole','Contrast','Both','Aligned','Seen','Ideal']:['Parts','Whole','Add','Blend','Recent','Known','Seen','Ideal']
options('sample',['First menu','Largest excess loss for '+names[0]])
options('reference',mixed?['Learn','Aligned','Both']:['Parts','Known','Seen'])
options('metric',['Final mean squared error','Excess goal loss','Intermediate mean squared error'])
$('metric').value='1'
function draw(){
let k=n('seed'),i=n('sample'),r=DATA.rows[k],s=DATA.stats[0],e=r.samples[i],p=n('metric'),q=n('pair')
let banks=mixed?e.bank[q]:[e.bank[q]]
$('signals').innerHTML='<p>Recorded menu at tick '+e.t+'. Goal '+F(e.goal)+'. Option '+(q+1)+' produces readings '+V(e.pair[q])+' and final value '+F(e.actual[q])+'. The last three columns describe the choice across all 16 options.</p>'+table(['Method','Predicted readings','Predicted value','Choice','Actual value of choice','Excess loss'],names.map((l,j)=>[l,V(e.code[q][j]),F(e.preds[j][q]),e.choices[j]+1,F(e.actual[e.choices[j]]),F(e.regret[j])]))+
table(['Stored predictions','Period 1','Period 2','Period 3','Selected periods by direction'],banks.map((b,j)=>[mixed?['Learn','Axes','Aligned'][j]:'Parts',...b.map(V),(mixed?r.meta.routes[j].ids:r.ids).map(x=>x+1).join(', ')]))+
(mixed?'<p>Directional alignment from 0 to 1, allowing for swapped directions and signs. Learned '+F(r.alignment[0])+', displayed '+F(r.alignment[1])+'. Contrast weights '+V(r.meta.weights[0])+', Both weights '+V(r.meta.weights[1])+'.</p>':'')+
'<p>Measured inputs and forecasts. Each plot scales to its own largest magnitude. Green extends above zero and rust below.</p>'+signals(e.x.map?e.x[q].map((v,j)=>['Input group '+(j+1),v]).concat(e.early[q].flatMap((v,j)=>[['Six-step forecast '+(j+1),v],['True early signal '+(j+1),DATA.early[k][i][q][j]]])):[])
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
