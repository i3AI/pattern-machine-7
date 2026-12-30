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
options('pair',Array.from({length:16},(_,i)=>'Push '+(i+1)))
function listen(){for(let id of ['seed','size','event','sample','reference','metric','pair'])$(id).onchange=draw;draw()}
function common(e,names){
const q=n('pair'),p=e.menu[q]
return '<p>Measured tick '+e.t+' · requested '+V(e.goal.slice(0,e.dims))+' · inspected push '+V(p)+'. Bars scale to each vector. Only the chosen push teaches the learner.</p>'+signals([['Correct outcome for inspected push',e.actual[q]]])+table(['Method','Forecast for inspected push','Chosen push','Actual result of choice','Excess loss'],names.map((s,j)=>[s,V(e.preds[j][q]),V(e.menu[e.choices[j]]),V(e.actual[e.choices[j]]),F(e.regret[j])]))
}
const names=['Repeat','Wide','Direct','Persist','Seen','Ideal']
options('size',['Persistent motion']);options('event',['First local','Early platform','Late platform','Return']);$('event').value='2'
options('metric',['Excess loss','Goal loss','Forecast error']);options('reference',['Repeat','Seen','Direct'])
function draw(){
let r=DATA.rows[n('seed')],s=DATA.stats[0],e=r.samples[2*n('event')+n('sample')],p=3*n('event')+n('metric'),q=n('pair')
$('signals').innerHTML=common(e,names)+signals([['Current sites',e.x.flat()],['Current platform',e.y]])+table(['Site','Next prediction','Next truth','Noise inputs'],e.early[q].map((x,i)=>[i+1,V(x.slice(0,2)),V(e.target[q][i].slice(0,2)),V(e.noise[i])]))
let a=Math.max(0,Math.min(8064,e.t-64))
$('trace').innerHTML='<svg viewBox="0 0 640 170"><path stroke="gray" d="M0 85H640 M'+((e.t-a)*5)+' 0v170"/>'+[4,5].map((j,i)=>'<polyline fill="none" stroke="'+['teal','coral'][i]+'" stroke-width="2" points="'+r.trajectory.slice(a,a+128).map((z,b)=>5*b+','+(85-80*z[j])).join(' ')+'"/>').join('')+'</svg><p>Ticks '+a+'–'+(a+127)+' · horizontal in teal, vertical in coral · center is zero, range −1 to 1.</p>'
$('summary').innerHTML=compare(s.cost[p],s.effects[n('reference')][p],names)
}
listen()
