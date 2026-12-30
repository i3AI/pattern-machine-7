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
const names=["Separate","Merged","Pool","Direct","Smooth"],phases=["First · 8 · Ink · frame","First · 8 · Ink · 32-frame average","First · 8 · Code · frame","First · 8 · Code · 32-frame average","First · 8 · Prose · frame","First · 8 · Prose · 32-frame average","Sparse · 4 · Ink · frame","Sparse · 4 · Ink · 32-frame average","Sparse · 4 · Code · frame","Sparse · 4 · Code · 32-frame average","Sparse · 4 · Prose · frame","Sparse · 4 · Prose · 32-frame average","Return · 8 · Ink · frame","Return · 8 · Ink · 32-frame average","Return · 8 · Code · frame","Return · 8 · Code · 32-frame average","Return · 8 · Prose · frame","Return · 8 · Prose · 32-frame average"]
options('scene',phases);options('sample',['First','Worst Separate']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
let long=n('scene')%2
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. '+(long?'The forecast stays fixed for the longer question.':'Slow weight '+F(a.w[j])+'.')+' Missing inputs marked −1. The initial state is 0.5.</p>'+signals([...(a.obs.length?[['Last measured frame',a.obs.at(-1)],['Last forecast',a.prior.at(-1)[j]]]:[]),['Fast',a.fast[j]],['Slow or held forecast',a.slow[j]],['Scored forecast',p],['Actual',a.truth]])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
