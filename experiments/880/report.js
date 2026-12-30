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
const names=["Loop","Readout","Local","Raw","Flat"],phases=["Sparse · 4 · Ink · Hidden after","Sparse · 4 · Ink · All before","Sparse · 4 · Ink · Hidden before","Sparse · 4 · Code · Hidden after","Sparse · 4 · Code · All before","Sparse · 4 · Code · Hidden before","Sparse · 4 · Prose · Hidden after","Sparse · 4 · Prose · All before","Sparse · 4 · Prose · Hidden before","Restored · 8 · Ink · Hidden after","Restored · 8 · Ink · All before","Restored · 8 · Ink · Hidden before","Restored · 8 · Code · Hidden after","Restored · 8 · Code · All before","Restored · 8 · Code · Hidden before","Restored · 8 · Prose · Hidden after","Restored · 8 · Prose · All before","Restored · 8 · Prose · Hidden before","Initial · 8 · Ink · Hidden after","Initial · 8 · Ink · All before","Initial · 8 · Ink · Hidden before","Initial · 8 · Code · Hidden after","Initial · 8 · Code · All before","Initial · 8 · Code · Hidden before","Initial · 8 · Prose · Hidden after","Initial · 8 · Prose · All before","Initial · 8 · Prose · Hidden before"]
options('scene',phases);options('sample',['First','Worst Loop']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
let after=n('scene')%3==0
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Missing readings are −1. Only other groups can supply current evidence. The table shows which positions count.</p>'+signals([['Initial forecast',a.prior[j]],...(after?[['Measurements across groups',a.obs]]:[]),['Forecast',p],['Actual',a.truth]])+table(['Group','Position','Scored','Prediction','Actual'],p.map((v,h)=>[Math.floor(h/3)+1,h+1,a.sel[h]?'yes':'',F(v),F(a.truth[h])]))
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
