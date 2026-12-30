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
const names=["Relations","Level","Activity","PCA","Full","Constant","Calibrated","Repeat"],phases=["64 examples · Ink · two ticks apart","64 examples · Ink · three high readings","64 examples · Code · two ticks apart","64 examples · Code · three high readings","64 examples · Prose · two ticks apart","64 examples · Prose · three high readings","112 examples · Ink · two ticks apart","112 examples · Ink · three high readings","112 examples · Code · two ticks apart","112 examples · Code · three high readings","112 examples · Prose · two ticks apart","112 examples · Prose · three high readings"]
options('scene',phases);options('sample',['First','Worst Relations']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Inputs to the encoder are standardized. Rows in the matrix correspond to earlier sensors.</p>'+signals([...(j<5?[['Past level features',a.x.slice(0,12)]]:[]),...(j<4?[['Retained code',a.code[j]]]:[]),...(j>=6?[['Past differences',a.past.slice(0,12)],['Past triples',a.past.slice(12)]]:[]),['Forecast',p],['Actual',a.truth]])+(j<5?table(['Earlier',...Array.from({length:12},(_,i)=>i+1)],Array.from({length:12},(_,i)=>[i+1,...a.x.slice(12+i*12,24+i*12).map(F)])):'')
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
