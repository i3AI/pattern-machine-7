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
return table(['Method','Mean loss','Difference','95% interval','Wins /'+s.support[p],'Worst','World'],labels.map((l,j)=>{let [m,lo,hi,n,w,u]=s.effects[p][j];return [l,'<meter max="'+max+'" value="'+s.cost[p][j]+'"></meter> '+R(s.cost[p][j]),...(j?[R(m),R(lo)+' to '+R(hi),n,R(w),u]:['reference','—','—','—','—'])]}))
}


const gallery=a=>'<div style="display:flex;flex-wrap:wrap">'+a.join('')+'</div>'
options('seed',DATA.rows.map(r=>'World '+r.seed))
options('domain',['Digits','Waves'])
const n=id=>+$(id).value

options('sample',['Most onsets','Largest average disadvantage vs Local','Largest average gain vs Local'])
options('size',['Both returns','Four sources','Twelve sources'])
options('subset',['All tiles','Onsets','Other quiet','Already changing'])
options('ref',['Forecast','Raw','Recent','Flat'])
const labels=['Forecast','Raw','Misplaced','Recent','Local','Flat','Copy']
function show(){
let r=DATA.rows[n('seed')],e=r.samples[3*n('domain')+n('sample')],s=DATA.stats,p=n('domain')*12+n('size')*4+n('subset')
$('signals').innerHTML='<p>Recorded frame '+e.t+'. White means bright. On the onset map white marks a quiet tile about to change.</p>'+gallery([...e.x.map((x,i)=>picture('Input '+(e.t-3+i),x)),picture('Upper forecast +4',e.group),picture('Actual +4',e.later),picture('Onsets',e.flag.map(row=>row.map(v=>+(v===1)))),...e.out.map((x,i)=>picture(labels[i]+' +2',x)),picture('Actual +2',e.target)])+table(['Tile','Now','Actual +2',...labels],e.flag.flat().map((f,i)=>{let a=i/7|0,b=i%7,now=0;for(let u=0;u<4;u++)for(let v=0;v<4;v++)now+=e.x[3][4*a+u][4*b+v]/16;return [(a+1)+','+(b+1)+(f===1?' *':''),F(now),F(e.target[a][b]),...e.out.map(x=>F(x[a][b]))]}))
let j=[0,1,3,5][n('ref')],order=[j,...labels.map((_,i)=>i).filter(i=>i!==j)]
let t={support:s.support,cost:{[p]:order.map(i=>s.cost[p][i])},effects:{[p]:order.map(i=>s[['effects','raw','recent','flat'][n('ref')]][p][i])}}
$('summary').innerHTML='<p>'+s.counts[p]+' tile observations from '+s.support[p]+' worlds. Selected world '+r.seed+' contributes '+r.counts[p]+'.</p>'+stats(t,p,order.map(i=>labels[i]))
}
for(let id of ['sample','seed','domain','size','subset','ref'])$(id).onchange=show
show()
