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
function tile(v,title,lost=[]){
return '<div style="display:inline-block;margin:6px;text-align:center"><svg role="img" aria-label="'+title+'" width="142" height="142" viewBox="0 0 14 14" style="background:#122637">'+v.flat().map((x,i)=>'<rect x="'+i%14+'" y="'+Math.floor(i/14)+'" width="1" height="1" fill="'+(lost.includes(i)?'#f4a942':'white')+'" opacity="'+Math.max(0,Math.min(1,x))+'"/>').join('')+'</svg><br>'+title+'</div>'}

const names=['Links','Frozen','Raw','Global','Soft','Alone','Direct','Told']
const periods=['Initial','Sign inputs','First 64 after change','Recovered','Signs again']
options('scene',periods);options('sample',['First','Largest excess vs Global']);options('region',periods)
options('point',['Highlighted',...Array.from({length:96},(_,i)=>'Hidden row '+i)])
$('scene').value='1';$('region').value='1'
function draw(){
let r=R[n('seed')],a=r.samples[2*n('scene')+n('sample')],i=n('region'),j=n('point')?n('point')-1:a.j,h=a.H[j],focus=a.H[a.j]
let grid='<svg width="100%" style="max-width:650px" viewBox="0 0 512 256" role="img" aria-label="Hidden groups and discovered neighbors">'+a.group.map((v,k)=>'<rect x="'+(3+32*(k%16))+'" y="'+(3+32*Math.floor(k/16))+'" width="26" height="26" rx="'+(a.I.includes(k)?13:2)+'" fill="'+['#337ea6','#d68841','#408a69','#9a69aa'][v]+'" stroke="'+(k==focus?'#ffe600':a.score[k]>.5?'#112c38':'none')+'" stroke-width="4"><title>Site '+k+' · link score '+F(a.score[k])+'</title></rect>').join('')+'</svg>'
$('io').innerHTML='<p>Tick '+a.t+'. Measured sites arranged in index order. Color shows actual group. Circles have visible outputs. Black outlines show links to yellow site '+focus+', where Links lost the most relative to Global on this tick. Outlines stay fixed when inspecting other predictions.</p>'+grid+'<p>Inspecting site '+h+' with input '+V(a.x[h])+'. Correct output '+F(a.y[h])+'.</p>'+table(['Model','Prediction','Squared error'],a.pred.map((v,k)=>[names[k],F(v[j]),F((v[j]-a.y[h])**2)]))+'<details><summary>All visible evidence</summary>'+table(['Site','Input','Output','Score vs '+focus],a.I.map(k=>[k,V(a.x[k]),F(a.y[k]),F(a.score[k])]))+'</details>'
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World','Precision','Recall',...names],values.map((a,k)=>[k,...R[k].links[i].map(F),...a.map(F)]))
}
for(let id of ['scene','seed','sample','region','point'])$(id).onchange=draw
draw()
