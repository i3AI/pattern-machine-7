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

const names=['Learned','Fixed','Broken','Bank','Known','Learned + links','Fixed + links'],hs=['8 sites','24 sites']
options('scene',hs);$('scene').value='1';options('sample',['Before · first','Before · worst','After · first','After · worst']);$('sample').value='2';options('lag',names)
options('region',hs.flatMap(v=>['After · late','Before · late','After · early','Before · early'].flatMap(x=>['Regret','Effect error','Missing links','Log rate error','Wrong duration class'].map(h=>v+' · '+x+' · '+h))));$('region').value='20'
function draw(){
let k=n('seed'),s=n('scene'),a=R[k].data[s].cases[n('sample')],i=n('region'),N=a.x.length,j=n('lag')
let data=R[k].data[s]
let graph=j===3?'<p>Bank uses multiple fixed time scales.</p>':'<svg role="img" aria-label="Rate estimates over blocks" viewBox="0 0 400 160" width="100%"><path d="M200 0V142 M8 134H392 M8 30H392" stroke="#b4bfc4" fill="none"/>'+data.rate[0].map((v,l)=>'<polyline points="'+data.learned.map((x,t)=>(8+t)+','+(144-254*x[j][l])).join(' ')+'" fill="none" opacity=".75" stroke="'+(v<.1?'#008576':'#c36328')+'" stroke-width="1.5"/>').join('')+'</svg><p>Rate by block. Green sites start slow and orange sites start fast. The middle line marks reversal. The horizontal lines mark the two actual rates.</p>'
let grid='<svg role="img" aria-label="Active links compared with true links" viewBox="0 0 '+(N*12)+' '+(N*12)+'" width="340">'+a.active[j].map((row,l)=>row.map((on,h)=>{let key=a.req[l]===h||a.req[(l+1)%N]===h;return '<rect x="'+(h*12)+'" y="'+(l*12)+'" width="11" height="11" fill="'+(on?(key?'#008576':'#8556aa'):(key?'#d06a29':'#dce6e8'))+'"><title>Reader '+l+' · sender '+h+'</title></rect>'}).join('')).join('')+'</svg>'
$('io').innerHTML=graph+grid+'<p>Measured links at block '+a.t+', tick '+a.j+'. Rows are readers, columns are senders. Green marks a useful active link, purple an unnecessary link, orange a missing one. Gray is unused. Select a method to change the matrix.</p>'+table(['Method','Common command','Regret'],names.map((v,l)=>[v,a.act[l],F(a.loss[l])]))+table(['Reader','Active messages (sender = value)','Predicted effects','True effects','Noisy answers','Goal weights'],a.goal.map((g,l)=>[l,a.active[j][l].map((on,h)=>on?h+' = '+F(a.v[j][h]):'').filter(Boolean).join(', '),V(a.p[j][l]),V(a.truth[l]),V(a.target[l]),V(g)]))+'<details><summary>Sender inputs and outputs · '+names[j]+'</summary>'+table(['Site','Filtered input','Message'],a.x[j].map((z,l)=>[l,V(j===3?z:z.slice(0,8)),F(a.v[j][l])])) +table(['Site','Sensors','True rate','Rate used'],a.sensor.map((v,l)=>[l,V(v),F(data.rate[a.t<192?0:1][l]),j===3?'multiple':F(data.learned[a.t][j][l])]))+'</details>'
let keep=i%5>=3?[0,1,2,4,5,6]:[0,1,2,3,4,5,6],pick=x=>keep.map(j=>x[j]),values=R.map(x=>pick(x.cost[i]))
$('scores').innerHTML=compare(avg(values),pick(DATA.stats[i]),pick(names))+table(['World','Always +1 regret',...pick(names)],values.map((v,j)=>[j,F(R[j].data[Math.floor(i/20)].baseline[Math.floor(i%20/5)]),...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
