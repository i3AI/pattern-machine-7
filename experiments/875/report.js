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
const names=["Loop","Random","Bare","BareRandom","Smooth"],phases=["Ink · Full returns · After","Ink · Full returns · Before","Ink · Return entry · After","Ink · Return entry · Before","Ink · First visit · After","Ink · First visit · Before","Code · Full returns · After","Code · Full returns · Before","Code · Return entry · After","Code · Return entry · Before","Code · First visit · After","Code · First visit · Before","Prose · Full returns · After","Prose · Full returns · Before","Prose · Return entry · After","Prose · Return entry · Before","Prose · First visit · After","Prose · First visit · Before"]
options('scene',phases);options('sample',['First','Worst Loop']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Three assigned sensors '+a.free.map(v=>v+1).join(', ')+' and one chosen sensor '+(a.pick[j]+1)+'. Targets '+a.target.map(v=>v+1).join(', ')+'. The check happens after the initial forecast.</p>'+signals([['Initial forecast for targets',a.target.map(q=>a.prior[j][q])],['Four actual readings',[...a.open,a.value[j]]],['After observing',a.target.map(q=>a.post[j][q])],['Scored prediction',p],['Hidden truth',a.truth]])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Circuit',...names],R[0].separate[i].map((_,t)=>[i%6>=4?1:t+2,...avg(R.map(r=>r.separate[i][t])).map(F)]))+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
