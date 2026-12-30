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
function scoreboard(i,names){
let a=R.map(r=>r.cost[i]),m=avg(a)
return table(['Method','Mean error','Relative to Local','Difference','95% interval','First method wins /12'],m.map((x,k)=>{let [d,l,h,w]=DATA.stats[i][k];return [names[k],F(x),(x/m[names.indexOf('Local')]).toFixed(3),F(d),F(l)+' to '+F(h),k?w:'—']}))+table(['World',...names],a.map((x,k)=>[k,...x.map(F)]))
}
const names=['Recipient','Local','Mean','Random','Frozen','Full','Appearance','Known']
const periods=['Initial','New digits','Texture','Return']
const all=[...periods.map(x=>x+' · matching'),...periods.map(x=>x+' · missing')]
options('scene',all);options('sample',['First','Worst relative to Local'])
options('region',all)
$('scene').value='1';$('region').value='1'
function draw(){
let a=R[n('seed')].samples[2*n('scene')+n('sample')],i=n('region')
let target=a.y[3].flat()
$('io').innerHTML='<p>Episode '+a.t+' (zero based). '+(a.j==3?'No match.':'Example '+(a.j+1)+' matches.')+' Brightness clipped for display only.</p>'+[0,1,2].map(j=>'<div style="display:inline-block">'+tile(a.a[j],'Before '+(j+1))+tile(a.y[j],'After '+(j+1))+'</div>').join('')+'<div>'+tile(a.a[3],'Fourth input')+tile(target.map((x,j)=>a.I.includes(j)?.25+.75*x:0),'8 visible sites',a.I)+tile(a.y[3],'Correct answer')+'</div><p>Orange marks visible sites, including black pixels. Values at indices '+a.I.join(', ')+' are '+V(a.I.map(j=>target[j]))+'.</p>'+table(['Weight','1','2','3','Default'],a.p.map((p,j)=>[['Recipient','Random','Frozen','Full'][j],...p.map(F)]))+'<h3>Actual predictions and hidden error</h3>'+a.pred.map((x,j)=>tile(x,names[j]+' · '+F(x.flat().reduce((s,v,h)=>s+(a.I.includes(h)?0:(v-target[h])**2),0)/188))).join('')
$('scores').innerHTML='<p>'+R.reduce((s,r)=>s+r.count[i],0)+' episodes. Mean weight on correct example (default if missing) for Recipient, Random, Frozen and Full respectively = '+V(avg(R.map(r=>r.weight[i])))+'.</p>'+scoreboard(i,names)
}
for(let id of ['scene','seed','sample','region'])$(id).onchange=draw
draw()
