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
const names=['Retrieve','Sample','Shuffle','Recent','Fresh','Split'],phases=["Late digits","First four machine returns","Later machine returns","Returns · trials 17–48","First four digits","All machine returns"]
options('scene',phases);options('sample',['First','Worst Retrieve regret']);options('lag',names);options('menu',['Acting','Independent']);options('region',phases.flatMap(s=>['Acting regret','Independent regret','Independent squared error'].map(t=>s+' · '+t)))
function digit(a,m,chosen){if(!a.image)return ''
let pos=a.x[m]
return '<p>Correct image for inspection only. Outlined options include the orange choice. Positions start at zero, by row.</p><svg width="210" viewBox="0 0 140 140">'+a.image.map((v,k)=>'<rect x="'+10*(k%14)+'" y="'+10*Math.floor(k/14)+'" width="10" height="10" fill="hsl(0 0% '+100*(1-v)+'%)" stroke="'+(pos[chosen]==k?'orange':pos.includes(k)?'teal':'none')+'" stroke-width="2"/>').join('')+'</svg>'}
function draw(){
let r=R[n('seed')],a=r.data[n('scene')][n('sample')],i=n('region'),j=n('lag'),m=n('menu'),chosen=a.pick[j][m],truth=a.true[m]
$('io').innerHTML='<p>Trial '+(a.i+1)+', '+(a.age+1)+' in this visit. '+names[j]+' chose option '+(chosen+1)+'. Only its acting choice produced a reading, '+F(a.true[0][a.pick[j][0]]+a.noise)+'. Bars scale independently.</p>'+table(['Option','Forecast','True effect','Decision'],truth.map((v,k)=>[k+1,F(a.pred[j][m][k]),F(v),(chosen==k?'Chosen ':'')+(v==Math.max(...truth)?'Best':'')]))+signals([['Predictions',a.pred[j][m]],['True effects',truth]])+digit(a,m,chosen)+a.x[m].map((opt,k)=>'<details '+(k==chosen?'open':'')+'><summary>Option '+(k+1)+'</summary>'+signals([...(a.image?[['Pixel position',[opt]]]:opt.map((x,b)=>['Panel '+(b+1),x])),['Learner input',a.z[m][k]]])+'</details>').join('')
if(j<3){
let slots=[],sel=[],when=r.tstart+Math.floor(a.i/8),start=0,back=r.tstart+r.starts[64]/8
for(let [t,slot,chosen] of r.logs[j]){
if(t>=when)break
if(slot<48)slots[slot]=(start+t)/2
start=t;sel=chosen
}
$('io').innerHTML+='<h3>Memory at this choice</h3><p>Each square represents a stored fit. Selected fits have a dark border. The color shows the source at the midpoint of the stored period, for evaluation only. Green is initial machine practice, orange is handwriting and blue is the machine after return.</p><svg viewBox="0 0 320 60" width="320">'+slots.map((mid,k)=>'<rect x="'+(3+(k%16)*20)+'" y="'+(3+Math.floor(k/16)*20)+'" width="14" height="14" fill="'+(mid<r.tstart?'#008576':mid<back?'#ce782e':'#5867b6')+'" stroke="'+(sel.includes(k)?'#102739':'none')+'" stroke-width="2"/>').join('')+'</svg>'
}
let v=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(v),DATA.stats[i],names)+table(['World',...names],v.map((w,j)=>[j,...w.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region','menu'])$(id).onchange=draw
draw()
