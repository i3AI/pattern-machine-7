const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
const n=id=>+$(id).value
function bars(x){let m=Math.max(...x.map(Math.abs),.01);return '<svg viewBox="0 0 320 70" width="320" role="img" aria-label="Signed channel values"><path d="M0 35H320" stroke="gray"/>'+x.map((v,i)=>'<rect x="'+(320*i/x.length)+'" y="'+(35-Math.max(v,0)*33/m)+'" height="'+(33*Math.abs(v)/m)+'" width="'+(320/x.length-1)+'" fill="'+(v>0?'#008576':'#b85c33')+'"><title>'+v.toFixed(4)+'</title></rect>').join('')+'</svg>'}
function signals(list){return list.map(([name,v])=>'<p><b>'+name+'</b><br>'+bars(v)+'<br>'+V(v)+'</p>').join('')}
function compare(a,d,l){return table(['Method','Loss','Difference','95% interval','Wins for reference /12','Worst difference','Slice'],l.map((name,i)=>{let [m,lo,hi,w,v,k]=d[i];return [name,F(a[i]),F(m),F(lo)+' to '+F(hi),w,F(v),k]}))}

options('seed',Array.from({length:12},(_,i)=>'Slice '+i))

const R=DATA.rows,avg=a=>a[0].map((_,i)=>a.reduce((s,x)=>s+x[i],0)/a.length)
const names=['Both','Delay','Mean','One','Fast','Other','Stale','NoRead']
options('scene',['Python','Image scans']);options('sample',['First question','Worst first-goal choice']);options('lag',['First','Second']);options('region',['Python','Images'].flatMap(t=>['Regret','Near squared error','Far squared error'].map(v=>t+' · '+v)))
function draw(){
let r=R[n('seed')],d=n('scene'),a=r.data[d][n('sample')],h=n('lag'),i=n('region'),v=a.target[h]
$('io').innerHTML='<p>Block '+a.t+', record '+a.j+'. Each choice receives one reading or none. Channels run from 0 to 7. Charts are scaled separately.</p>'+signals([['Public reading',a.h],['Goal',a.g[h]],['Live forecast',a.context[0]],['Delayed forecast',a.context[1]]])+table(['Model','Channel','Reading','Predicted change','Answer','Regret'],names.map((s,j)=>[s,a.ix[h][j]<0?'none':a.ix[h][j],j==7?'—':F(a.seen[h][j]),F(a.pred[h][j]),F(v),F(Math.abs(v)-(a.pred[h][j]>=0?v:-v))]))+[0,8].map(k=>'<details><summary>'+(k?'Far':'Near')+' forecasts by channel</summary>'+table(['Model',0,1,2,3,4,5,6,7],[['Target',...a.y.slice(k,k+8).map(F)],...names.map((s,j)=>[s,...a.p[h][j].slice(k,k+8).map(F)])])+'</details>').join('')
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['Request change vs Both',...names],[[ 'Fraction',...avg(R.map(x=>x.change[Math.floor(i/3)])).map(F)]])+table(['Period',...names],[['First visit','first'],['First 16 blocks back','early'],['Last 64 blocks','late']].map(([v,k])=>[v,...avg(R.map(x=>x[k][i])).map(F)]))+table(['Slice',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
