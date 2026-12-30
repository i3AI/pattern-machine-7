const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const F=x=>x.toFixed(5),V=a=>a.map(v=>v.toFixed(2)).join(' ')
function picture(label,values){
let d=values.length;let cells=Array.from({length:784},(_,i)=>values[Math.floor(Math.floor(i/28)*d/28)][Math.floor(i%28*d/28)]).map((v,i)=>{let n=Math.round(255*v);return n?'<rect x="'+(i%28)+'" y="'+Math.floor(i/28)+'" width="1" height="1" fill="rgb('+n+','+n+','+n+')"/>':''}).join('')
return '<figure style="margin:6px;width:142px"><svg style="width:140px;background:#000" viewBox="0 0 28 28" shape-rendering="crispEdges" role="img" aria-label="'+label+'">'+cells+'</svg><figcaption>'+label+'</figcaption></figure>'
}
function stats(s,p,labels){
const R=x=>x.toFixed(7),max=Math.max(...s.cost[p])
return table(['Method','Mean loss','Difference','95% interval','Wins /12','Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}


const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
options('seed',DATA.rows.map(r=>'World '+r.seed))
options('domain',['Digits','Waves'])
const n=id=>+$(id).value

const names=['Joint','Fine','Shift','Slow','Random','None','Oracle']
options('model',names);options('phase',['One','Four','Twelve','Both returns']);$('phase').value='3'
options('measure',['Current','Next frame','Four ahead','Coverage']);$('measure').value='1'
options('sample',['One','Four','Twelve','Largest excess over Fine'])
const grid=a=>Array.from({length:7},(_,i)=>a.slice(i*7,i*7+7).map(Number))
function draw(){
 let j=n('domain'),e=DATA.rows[n('seed')].samples[4*j+n('sample')],i=n('model'),mask=grid(e.mask[i])
 let acquired=e.obs.map((row,u)=>row.map((v,l)=>mask[Math.floor(u/4)][Math.floor(l/4)]?e.truth[u][l]:v))
 $('signals').innerHTML='<p>Frame '+e.t+' · '+names[i]+'. White squares mark high noise or purchases on the two masks. These are measured frames and predictions.</p>'+gallery([picture('Earlier fine prediction',e.f[i]),picture('Earlier slow prediction',grid(e.c[i])),picture('Noisy input',e.obs),picture('Hidden high noise',grid(e.high)),picture('Purchases',mask),picture('Acquired',acquired),picture('Clean target',e.truth),picture('Next forecast',e.p[i]),picture('Next actual',e.next),picture('Four ahead',grid(e.q[i])),picture('Actual tile means',e.later)])
 $('summary').innerHTML=stats(DATA.stats,j*16+4*n('phase')+n('measure'),names)
}
for(let id of ['seed','domain','sample','model','phase','measure'])$(id).onchange=draw
draw()
