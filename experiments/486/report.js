const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Live','Late','Pair','Flat'],F=x=>x.toFixed(3),A=[2048,8192,32768],D=['Motion','Code','Both equally']
options('seed',R.map(r=>r.seed));options('age',A);options('slots',[128,2048]);options('step',R[0].scores[0][0].examples.map(e=>e.i+' · '+(e.i%1024<512?'motion':'code')))
options('domain',D);options('control',['Pair','Late','Flat']);options('window',['All visits','First 64 steps of each return','First visits','Returns']);options('phase',['After six readings','Before readings'])
function interval(x){return x[0].toFixed(2)+' ['+x[1].toFixed(2)+', '+x[2].toFixed(2)+']'}
function draw(){
 const c=+$('slots').value,t=+$('age').value,r=R[$('seed').value],q=r.scores[c][t],e=q.examples[$('step').value]
 $('example').innerHTML='<p>Input at this step · '+e.truth.map((x,i)=>e.mask[i]?F(x):'?').join(' / ')+'</p>'+e.mask.map((m,i)=>m?'':'<h4>Channel '+(i+1)+' · target '+F(e.truth[i])+'</h4><p>Live fast forecast '+F(e.trace[0][0][i])+' · slow forecast '+F(e.trace[0][1][i])+'</p>'+table(['Model','Before','After','Memory estimate','Memory weight'],K.map((k,j)=>[k,F(e.p[0][j][i]),F(e.p[1][j][i]),j<2?F(e.trace[j][4][i]):'—',j<2?F(e.trace[j][5][i]):'—']))).join('')
 const d=+$('domain').value,key=['Pair','Late','Flat'][$('control').value],w=+$('window').value,p=1-(+$('phase').value)
 const values=[0,1].map(s=>A.map((_,i)=>S[key+s+i][d]))
 const yMax=Math.max(1,...values.flat(1).flatMap(x=>x.slice(1,3).map(Math.abs)))*1.2
 const y=v=>126-96*v/yMax
 $('curve').innerHTML='<svg viewBox="0 0 620 260" width="100%" role="img" aria-label="Mean percent saved by Live with paired intervals"><path d="M40 126H600" stroke="#8396a3" stroke-dasharray="5 5"/><text x="8" y="131" fill="currentColor">0%</text>'+values.map((arr,s)=>{
 const color=['#14776f','#c15c29'][s],x=i=>100+202*i+26*s
 return '<polyline fill="none" stroke="'+color+'" stroke-width="2" points="'+arr.map((v,i)=>x(i)+','+y(v[0])).join(' ')+'"/>'+arr.map((v,i)=>'<line x1="'+x(i)+'" y1="'+y(v[1])+'" x2="'+x(i)+'" y2="'+y(v[2])+'" stroke="'+color+'" stroke-width="3"/><circle cx="'+x(i)+'" cy="'+y(v[0])+'" r="5" fill="'+color+'"/><text x="'+(x(i)+(s?12:-12))+'" y="'+(y(v[0])+4)+'" fill="'+color+'" text-anchor="'+(s?'start':'end')+'">'+v[0].toFixed(2)+'</text>').join('')
 }).join('')+A.map((v,i)=>'<text x="'+(113+i*202)+'" y="251" fill="currentColor" text-anchor="middle">'+v+' steps</text>').join('')+'</svg>'
 $('numbers').innerHTML=table(['Prior steps','Slots','Gain % [95% interval]','Positive runs','Worst gain %'],A.flatMap((a,i)=>values.map((v,s)=>[a,[128,2048][s],interval(v[i]),v[i][3]+'/16',v[i][4].toFixed(2)])))
 const loss=(a,j,h,s)=>R.reduce((total,r)=>{let q=r.scores[s][a],b=w===1?q.early:q.visits;return total+(w==0?(b[h][p][j]+b[h+2][p][j])/2:b[h+(w===2?0:2)][p][j])},0)/R.length
 $('raw').innerHTML=table(['Prior steps','Slots','Domain',...K],A.flatMap((a,i)=>[0,1].flatMap(s=>[0,1].map(h=>[a,[128,2048][s],D[h],...K.map((k,j)=>F(loss(i,j,h,s)))]))))
 $('cost').innerHTML=table(['Prior steps','Fast updates','Slow updates','Keys scanned · 128','Keys scanned · 2,048'],A.map((v,i)=>[v,v,v/4,...[0,1].map(s=>R[0].scores[s][i].scans.toLocaleString('en-US'))]))
}
for(const id of ['seed','age','slots','step','domain','control','window','phase'])$(id).onchange=draw
draw()
