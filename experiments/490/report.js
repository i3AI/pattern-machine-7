const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Forecast','Latest','Mean','Project','Full'],F=x=>x.toFixed(4),P=x=>x.toFixed(2),A=[8,64]
options('seed',R.map(r=>r.seed));options('width',A);options('age',[2048,32768]);$('age').value='1';$('width').value='1'
options('sample',R[0].scores[0][0].samples.map((e,i)=>i===11?'Largest extra error':e.i+(e.i%256<128?' motion':' code')))
options('tick',[1,2,3,4]);options('domain',['Motion','Code','Both equally']);options('period',['All visits','First 64 steps on return'])
options('relative',K.slice(1))
function draw(){
 const t=+$('age').value,c=+$('width').value,d=+$('domain').value,l=+$('tick').value,e=R[$('seed').value].scores[c][t].samples[$('sample').value]
 const channels=e.mask.map((m,i)=>m?-1:i).filter(i=>i>=0),head=channels.map(i=>'Channel '+(i+1))
 $('io').innerHTML='<h4>Block '+e.i+' · '+(e.i%256<128?'motion':'code')+'</h4>'+table(['Slow forecast','Message',...head],[...e.slow,e.target].map((x,i)=>[K[i]||'Target',i<4?e.msg[i].map(v=>v>0?'＋':'−').join(''):i===4?'32 values':'—',...channels.map(j=>F(x[j]))]))+'<p>Visible step · '+e.truth[l].map((v,i)=>e.mask[i]?F(v):'?').join(' / ')+'</p>'+table(['Next sign',...head],[...e.fast[l],e.truth[l].map(x=>x>=0?1:-1)].map((x,i)=>[['Fast','Running mean','Target'][i],...channels.map(j=>F(x[j]))]))
 $('history').innerHTML=table(['Step',1,2,3,4,5,6,7,8],e.history.map((x,i)=>[i+1,...x.map(F)]))
 const z=DATA.stats[+$('period').value?'early':'visits'],avg=a=>d===2?(a[0]+a[1])/2:a[d],fmt=a=>P(a[0])+' ['+P(a[1])+', '+P(a[2])+']'
 $('plots').innerHTML=table(['Width','Model','Error','Forecast gain % [95% interval]','Positive runs'],A.flatMap((w,j)=>K.map((k,i)=>{let m=avg(z.error[j][t].map(v=>v[i])),ci=z.effect[j][t][d][i-1];return [w,k,F(m)+'<br><meter min="0" max="0.6" value="'+m+'"></meter>',i?fmt(ci):'Reference',i?ci[3]+'/16':'—']})))+'<p>Change in advantage over Latest with width, in percentage points · '+fmt(z.change[t][d][0])+'</p>'
 const k=+$('relative').value
 const effects=[0,1,2].flatMap(i=>A.map((w,j)=>({w,i,ci:z.effect[j][t][i][k]})))
 const span=Math.max(1,...effects.flatMap(r=>r.ci.slice(1,3).map(Math.abs)))*1.05
 const px=x=>350+180*x/span
 $('effects').innerHTML='<svg role="img" aria-label="Percentage saved by forecasts for each source at both widths" viewBox="0 0 680 260" width="100%"><path d="M350 22V250" stroke="currentColor" stroke-dasharray="3 3"/><text x="350" y="16" fill="currentColor" text-anchor="middle">0%</text>'+effects.map(({w,i,ci},j)=>{
 const y=40+j*38,color=w===8?'#15776d':'#bb5824'
 return '<text x="8" y="'+(y+5)+'" fill="currentColor">'+['Motion','Code','Both'][i]+' · '+w+' units</text><path d="M'+px(ci[1])+' '+y+'H'+px(ci[2])+'" stroke="'+color+'" stroke-width="3"/><circle cx="'+px(ci[0])+'" cy="'+y+'" r="6" fill="'+color+'"/><text x="560" y="'+(y+5)+'" fill="currentColor">'+P(ci[0])+'%</text>'
 }).join('')+'</svg>'+table(['Source','Change in points [95% interval]'],['Motion','Code','Both equally'].map((n,i)=>[n,fmt(z.change[t][i][k])]))
 $('fast').innerHTML=table(['Width','Gain over running mean · all visits %'],A.map((w,j)=>[w,fmt(DATA.stats.fast.effect[j][t][d][0])]))
 $('bits').innerHTML=table(['Width',...K.slice(0,4)],A.map((w,j)=>[w,...K.slice(0,4).map((_,k)=>{const b=R.flatMap(r=>r.scores[j][t].bits.filter((_,i)=>d===2||i%2===d).flatMap(a=>a[k]));return P(100*b.filter(v=>v===0||v===1).length/b.length)+'%'})]))
}
for(const id of ['seed','width','age','sample','tick','domain','period','relative'])$(id).onchange=draw
draw()
