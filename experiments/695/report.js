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
const names=['Link','Alone','Rotated','Dense','Prior','Label','Intact','Original before','Original after']
options('scene',['Forecasts','Teaching']);options('sample',['Intact site','Reassigned site','Largest Link error']);options('lag',Array.from({length:14},(_,i)=>'Channel '+i));options('region',['All','Intact sites','Reassigned sites'].flatMap(t=>['Missing','Future','Regret'].map(h=>t+' · '+h)))
function draw(){
let k=n('seed'),d=R[k],a=d.data[n('sample')],i=n('region'),j=n('lag'),z=a.i,o=d.orig
let plot='<svg viewBox="0 0 340 125" width="100%" role="img" aria-label="Teaching weights over 64 episodes"><path d="M0 60H340" stroke="gray"/>'+[0,3].map((v,l)=>'<polyline fill="none" stroke="'+['#008576','#b85c33'][l]+'" stroke-width="2" points="'+d.tr.map((r,h)=>(8+5*h)+','+(110-100*r.start[v][z])).join(' ')+'"/>').join('')+'</svg>'
$('io').innerHTML=(n('scene')?plot+'<p>Measured teaching weight on map 1, from 0 to 1 for this site. Green is Link and orange is Dense. At test all methods start from even odds.</p>':signals([['Actual new panel',a.actual],['Link estimate',a.p[0]],['Decision weights',a.goal]]))+'<p>Receiver '+z+', tick '+a.t+', noisy readings '+V(a.y)+' on channels '+a.x.join(' and ')+'. The table shows the weight on the second map after eight local pairs, then the predictions for channel '+j+'.</p>'+table(['Method','Weight','Now','Actual','Next','Actual','Choice','Regret'],names.slice(0,7).map((name,l)=>[name,F(a.use[l]),F(a.p[l][j]),F(a.actual[j]),F(a.f[l][j]),F(a.next[j]),a.action[l],F(a.loss[l])]))+'<details><summary>Eight local pairs used without a teacher</summary>'+table(['Channels','Checks'],a.channels.map((v,t)=>[v.join(', '),V(a.history[t])]))+'</details><p>Separate retention example. Original panel, first test query at site 0, readings '+V(o.y)+' on '+o.x.join(' and ')+'.</p>'+table(['Copy','Weight','Prediction','Actual'],o.p.map((p,l)=>[names[7+l],F(o.use[l]),F(p[j]),F(o.actual[j])]))
let values=R.map(x=>x.cost[i])
$('scores').innerHTML=compare(avg(values),DATA.stats[i],names)+table(['World',...names],values.map((v,j)=>[j,...v.map(F)]))
}
for(let id of ['seed','scene','sample','lag','region'])$(id).onchange=draw
draw()
