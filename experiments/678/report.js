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

const names=['Value','Association','Locked','Random','Dense','Told'],hs=['8 sites','24 sites']
options('scene',hs);$('scene').value='1';options('sample',['Before · first','Before · worst','After · first','After · worst']);$('sample').value='2';options('lag',names)
options('region',hs.flatMap(v=>['After · late','Before · late','After · early','Before · early'].flatMap(x=>['Regret','Effect error','Missing links'].map(h=>v+' · '+x+' · '+h))));$('region').value='12'
function draw(){
let k=n('seed'),s=n('scene'),a=R[k].data[s].cases[n('sample')],i=n('region'),N=a.x.length,j=n('lag')
let grid='<svg role="img" aria-label="Active links compared with true links" viewBox="0 0 '+(N*12)+' '+(N*12)+'" width="340">'+a.active[j].map((row,l)=>row.map((on,h)=>{let key=a.req[l]===h||a.req[(l+1)%N]===h;return '<rect x="'+(h*12)+'" y="'+(l*12)+'" width="11" height="11" fill="'+(on?(key?'#008576':'#8556aa'):(key?'#d06a29':'#dce6e8'))+'"><title>Reader '+l+' · sender '+h+'</title></rect>'}).join('')).join('')+'</svg>'
$('io').innerHTML=grid+'<p>Measured links at block '+a.t+', tick '+a.j+'. Rows are readers, columns are senders. Green marks a useful active link, purple an unnecessary link, orange a missing one. Gray is unused. Select a method to change the matrix.</p>'+table(['Method','Common command','Regret'],names.map((v,l)=>[v,a.act[l],F(a.loss[l])]))+table(['Reader','Active messages (sender = value)','Predicted effects','True effects','Noisy answers','Goal weights'],a.goal.map((g,l)=>[l,a.active[j][l].map((on,h)=>on?h+' = '+F(a.v[j][h]):'').filter(Boolean).join(', '),V(a.p[j][l]),V(a.truth[l]),V(a.target[l]),V(g)]))+'<details><summary>Sender inputs and outputs · '+names[j]+'</summary>'+table(['Site','Current sensors then two averages','Message'],a.x.map((z,l)=>[l,V(z),F(a.v[j][l])]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World','Always +1 regret',...names],values.map((v,j)=>[j,F(R[j].data[Math.floor(i/12)].baseline[Math.floor(i%12/3)]),...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
