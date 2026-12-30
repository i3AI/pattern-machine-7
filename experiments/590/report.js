const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','World'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'World '+i))
options('sample',['First choice','Largest loss above best for main learner'])
options('pair',Array.from({length:16},(_,i)=>'Option '+(i+1)))
function listen(){for(let id of ['seed','size','event','sample','reference','metric','pair'])$(id).onchange=draw;draw()}
function common(e,names){
const q=n('pair'),p=e.menu[q]
return '<p>Measured tick '+e.t+' · requested '+V(e.goal.slice(0,e.dims))+' · selected four-motor option '+p.join(' and ')+'. Bars scale to each vector. All four outcomes are observed.</p>'+signals([['Correct outcome for inspected pair',e.actual[q]]])+table(['Method','Forecast for inspected option','Chosen motors','Actual result of choice','Excess loss'],names.map((s,j)=>[s,j===3?'No forecast':V(e.preds[j===4?3:j][q]),e.menu[e.choices[j]].join(' + '),V(e.actual[e.choices[j]]),F(e.regret[j])]))
}
const names=['Repeat','Freeze','Wide','First','Ideal']
options('size',['Acting throughout']);options('event',['Local','Joint','Local return']);$('event').value='1'
options('reference',['Repeat','Freeze','Ideal'])
options('metric',['First local','First 2,048 joint','Last 2,048 joint','Returning local','Local probe before','Joint probe before','Local probe after','Joint probe after']);$('metric').value='2'
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],e=r.samples[2*n('event')+n('sample')],p=n('metric'),q=n('pair')
$('signals').innerHTML=common(e,names)+'<p>First has no forecast. Ideal sees the correct result. The selector inspects a four-motor option across all methods.</p>'+signals(e.inputs[q].map((v,j)=>['Motor '+(j+1),v]))+table(['Early readings','Pair A','Pair B'],e.early.map((a,j)=>[names[j],...a[q].map(V)]).concat([['True effects',...e.target[q].map(V)]]))
$('probes').innerHTML='<h3>Held-out checks · measured</h3><p>Each bar shows excess loss for the selected world, lower is better.</p>'+table(['Goal','Before joint practice','Before local return'],['Local','Joint'].map((l,j)=>[l,...[4+j,6+j].map(k=>'<meter min="0" max="1" value="'+r.cost[k][0]+'"></meter> '+F(r.cost[k][0]))]))+table(['World','Local change · positive is worse','Joint gain · positive is better'],DATA.rows.map(b=>[b.seed,F(b.cost[8][0]),F(b.cost[9][0])]))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
