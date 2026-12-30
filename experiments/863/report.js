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
const names=["Shared","Private","Displaced","Random","Known","Copy","Direct","Present","Mean"],phases=["Ink · next","Ink · four ahead","Code · next","Code · four ahead","Prose · next","Prose · four ahead"]
options('scene',phases);options('sample',['Original silent · first','Original silent · worst Shared','Moved silent · first','Moved silent · worst Shared']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j],s=+(j!=7)
$('io').innerHTML='<p>Frame '+a.i+' · '+names[j]+'. Missing readings are marked −1. Mean ignores the input. Present restores the silent observer.</p>'+signals([['Previous readings',a.x[0][s]],['Current readings',a.x[1][s]],...(j==8?[]:[['Previous input',j==6?a.f[0][s]:a.code[0][s][j<5?j:0]],['Current input',j==6?a.f[1][s]:a.code[1][s][j<5?j:0]]]),['Prediction',p],['Actual',a.truth]])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))+table(['Silent observer',...names],[0,1].map(s=>[s?'Moved':'Original',...avg(R.map(r=>r.direction[Math.floor(i/2)][s][i%2])).map(F)]))}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
