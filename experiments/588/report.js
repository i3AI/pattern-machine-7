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
options('pair',Array.from({length:16},(_,i)=>'Pair '+(i+1)))
function listen(){for(let id of ['seed','size','event','sample','reference','metric','pair'])$(id).onchange=draw;draw()}
function common(e,names){
const q=n('pair'),p=e.menu[q]
return '<p>Measured menu '+e.t+' · requested '+V(e.goal.slice(0,e.dims))+' · selected input pair '+p.join(' and ')+'. Bars scale to each vector. All four outcomes are observed.</p>'+signals([['Correct outcome for inspected pair',e.actual[q]]])+table(['Method','Forecast for inspected pair','Chosen motors','Actual result of choice','Excess loss'],names.map((s,j)=>[s,V(e.preds[j][q]),e.menu[e.choices[j]].join(' + '),V(e.actual[e.choices[j]]),F(e.regret[j])]))
}
options('size',['12 · 2,048','12 · 32,768','48 · 2,048','48 · 32,768']);$('size').value='3'
options('metric',['Excess loss','Forecast error']);options('event',['Test']);options('reference',['Send','Given'])
function draw(){
let i=n('size'),r=DATA.rows[12*i+n('seed')],s=DATA.stats[i],e=r.samples[n('sample')],p=n('metric')
let names=['Send','Alone','Shift','Fixed','Given'];if(i<2)names.push('Credit');names.push('Ideal')
$('signals').innerHTML=common(e,names)+signals([['Left readings',e.inputs[n('pair')][0]],['Right readings',e.inputs[n('pair')][1]]])+table(['Code','Left','Right'],e.codes.map((a,j)=>[names[j],...a[n('pair')].map(V)]))+table(['Selected world','Left overlap','Right overlap'],r.angles.map((a,j)=>[names[j],...a.map(F)]))
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
