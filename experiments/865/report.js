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
const names=["Loop","Pool","Separate","Frozen","Recent","Flat","Mean"],phases=["Full · Early return · Ink · Fast","Full · Early return · Ink · Slow","Full · Early return · Code · Fast","Full · Early return · Code · Slow","Full · Early return · Prose · Fast","Full · Early return · Prose · Slow","Full · Late return · Ink · Fast","Full · Late return · Ink · Slow","Full · Late return · Code · Fast","Full · Late return · Code · Slow","Full · Late return · Prose · Fast","Full · Late return · Prose · Slow","Full · First visit late · Ink · Fast","Full · First visit late · Ink · Slow","Full · First visit late · Code · Fast","Full · First visit late · Code · Slow","Full · First visit late · Prose · Fast","Full · First visit late · Prose · Slow","Discount · Early return · Ink · Fast","Discount · Early return · Ink · Slow","Discount · Early return · Code · Fast","Discount · Early return · Code · Slow","Discount · Early return · Prose · Fast","Discount · Early return · Prose · Slow","Discount · Late return · Ink · Fast","Discount · Late return · Ink · Slow","Discount · Late return · Code · Fast","Discount · Late return · Code · Slow","Discount · Late return · Prose · Fast","Discount · Late return · Prose · Slow","Discount · First visit late · Ink · Fast","Discount · First visit late · Ink · Slow","Discount · First visit late · Code · Fast","Discount · First visit late · Code · Slow","Discount · First visit late · Prose · Fast","Discount · First visit late · Prose · Slow"]
options('scene',phases);options('sample',['First group','Worst group for Loop']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],s=n('scene')%2,m=j==1||j==5?a.prior:a.messages.map(w=>w[j])
$('io').innerHTML='<p>Group '+a.i+' · '+names[j]+'. Fast shows its first frame. Slow shows the whole group average. Mean ignores recent inputs.</p>'+signals([...(j==6?[]:s?[['Older average',m[0]],['Newer average',m[1]]]:[['Older frame',a.history[0]],['Newer frame',a.history[1]],...(j==2?[]:[[j==5?'Previous actual average':'Slow forecast',j==5?a.prior[1]:a.slow[j]]])]),['Prediction',p.slice(0,12)],['Actual',a.truth.slice(0,12)]])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
