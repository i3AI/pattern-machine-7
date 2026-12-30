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
const names=["Learned","Magnitude","Recent","Calibrated","Constant","Random"],phases=["Frame · Ink · inspect","Frame · Ink · combine","Frame · Code · inspect","Frame · Code · combine","Frame · Prose · inspect","Frame · Prose · combine","Eight-frame mean · Ink · inspect","Eight-frame mean · Ink · combine","Eight-frame mean · Code · inspect","Eight-frame mean · Code · combine","Eight-frame mean · Prose · inspect","Eight-frame mean · Prose · combine"]
options('scene',phases);options('sample',['First','Worst for Learned']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],f=n('scene')%2
$('io').innerHTML='<p>Forecast '+(a.i+1)+' · '+names[j]+(f?' · noise variance '+a.var:' · three readings checked')+'</p>'+signals([['Original',a.p],['Predicted squared error',a.risk[j]],['Final estimate',p],['Actual',a.truth]])+table(['Position','Original','Risk',f?'Noisy reading':'Checked','Estimate','Answer'],p.map((y,h)=>[h+1,F(a.p[h]),F(a.risk[j][h]),f?F(a.noisy[h]):a.chosen[j][h]?'Yes':'–',F(y),F(a.truth[h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
