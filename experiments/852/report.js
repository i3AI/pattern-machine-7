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
const names=["Prior","Plain","Last","Stale","Readout","Supplied"],phases=["Handwriting · shifted · first","Handwriting · shifted · frames 2–8","Handwriting · return · first","Handwriting · return · frames 2–8","Code · shifted · first","Code · shifted · frames 2–8","Code · return · first","Code · return · frames 2–8","Prose · shifted · first","Prose · shifted · frames 2–8","Prose · return · first","Prose · return · frames 2–8"]
options('scene',phases);options('sample',['First','Worst for Prior']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Block '+(a.i+1)+' · '+names[j]+' · frame '+(a.t+1)+' · Readout weight '+F(a.alpha)+'.</p>'+signals([['Reference, centered',a.r[j]],['Slow prediction, centered',a.r[0]],['Prediction',p],['Actual',a.truth]])+table(['Position','Prediction','Answer'],p.map((y,h)=>[h+1,F(y),F(a.truth[h])]))+'<details><summary>Inputs before prediction</summary>'+table(['Frame','Visible inputs before this forecast'],a.x.slice(0,a.t).map((z,h)=>[h+1,z.map(x=>x<0?'–':F(x)).join(' ')]))+signals([['Two frames back at block start',a.past[j][0]],['Last frame at block start',a.past[j][1]],['Older visible average',a.hist[0]],['Recent visible average',a.hist[1]]])+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
