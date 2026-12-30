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

const names=['Centered','Raw','Mean','Fixed centered','Old offset','Old reader','Old sender'],domains=['Code','Handwriting']
options('scene',domains.flatMap(v=>['first','return','second'].map(h=>v+' · '+h)));options('sample',['Tick 24','Worst Both forecast']);options('lag',Array.from({length:8},(_,i)=>'Channel '+i));options('region',domains.flatMap(v=>['first','return','second','early fresh','early second'].flatMap(h=>['pooled','one tick','four ticks'].map(z=>v+' · '+h+' · '+z))))
function draw(){
let k=n('seed'),s=n('scene'),d=Math.floor(s/3),b=s%3,a=R[k].data[b===2?1-d:d][b][n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Test block '+a.t+', tick '+a.j+'. Histories run from oldest to newest. Positive values in green. Plots scale independently.</p>'+signals([['Channel history',a.x[j]],['Deviation history',a.xc[j]],['Slow estimate',[a.mean[j]]],['Actual values one and four ticks later',a.target[j]]])+table(['Method','Reader inputs','Bias','Forecast'],names.slice(0,a.p.length).map((v,l)=>[v,l===2?F(a.mean[j]):V(a.msg[l][j]),l===2?'–':V(a.bias[l][j]),V(a.p[l][j])]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names.slice(0,4))+table(['Pair',...names.slice(0,4)],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
