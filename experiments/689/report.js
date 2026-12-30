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

const names=['Learned','Single','Random','Known','Frozen','Cluster','No context']
options('scene',['Original speeds','Exchanged speeds']);options('sample',['First','Worst Learned']);options('lag',names.slice(0,6));options('region',['Mixed stream','Isolated sources'])
function draw(){
let k=n('seed'),d=R[k].data[n('scene')],a=d.examples[n('sample')],i=n('region'),j=n('lag')
$('io').innerHTML='<p>Measured membership for '+names[j]+'. Each bar is one sensor. Bar height is its weight for memory zero. Green and orange identify the two actual sources, which can exchange names.</p><svg viewBox="0 0 480 120" width="100%" role="img" aria-label="Sensor memberships">'+d.w[j][0].map((v,t)=>'<rect x="'+20*t+'" y="'+(106-v*100)+'" width="17" height="'+(v*100+1)+'" fill="'+(d.src[t]?'#008576':'#b85c33')+'"/><text x="'+20*t+'" y="118" font-size="10" fill="currentColor">'+t+'</text>').join('')+'</svg><p>Mixed test block '+a.block+', tick '+a.t+', stream '+a.lane+'. Sensor '+a.x+' read '+a.y+'. Predict sensor '+a.target+'. Actual reading '+a.truth+'. Beliefs range from −1 (certain negative) to +1 (certain positive). Each pair shows both memories. Signed reliability indicates agreement with a positive hidden state.</p>'+table(['Method','Earlier belief','Input weights','Input reliability','Updated belief','Output weights','Output reliability','Forecast +','Target'],names.map((v,l)=>[v,...a.V.map(h=>l===6?'–':V(h[l])),F(a.p[l]),+(a.truth>0)]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
