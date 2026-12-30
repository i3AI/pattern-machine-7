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
const names=["Learned","Recent","Short","Raw","Equal","Live"],phases=["Ink · all","Ink · first 64","Ink · reverse","Code · all","Code · first 64","Code · reverse"]
options('scene',phases);options('sample',['First','Worst for Learned']);options('lag',names);options('region',phases)
function draw(){
let i=n('region'),j=n('lag'),a=R[n('seed')].data[n('scene')][n('sample')],v=R.map(r=>r.cost[i]),p=a.pred[j]
$('io').innerHTML='<p>Tick '+a.i+' · '+names[j]+'. Bars scale separately.</p>'+signals([['Forecast',p],['Actual four ticks later',a.truth]])+table(['Sensor','Neighbors including self','Forecast','Actual'],p.map((x,h)=>[h+1,a.edge[h].map(l=>l+1).join(' '),F(x),F(a.truth[h])]))+'<details><summary>Inputs and individual predictions</summary>'+table(['Tick','Readings'],a.x.map((x,h)=>[a.i+h-2,V(x)]))+ (j==5?'Live uses one refitted model.':signals([['Recent short errors',a.short],['Raw summary',a.raw]])+table(['Pair','One tick','Four ticks','Score','True relative error','Weight'],a.four.map((x,h)=>[h+1,V(a.one[h]),V(x),F(a.score[j][h]),F(a.target[h]),F(a.W[j][h])])))+'</details>'
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['Stream',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
