const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,F=x=>x.toFixed(4),L=['Teach','Stop','Random','Direct','Wide','Table'],K=['Teach','Stop','Random','Mean']
options('seed',R.map(r=>r.seed));options('age',[2048,32768]);$('age').value='1';options('tick',[1,2,3,4]);options('sample',R[0].scores[0].samples.map((e,i)=>i===11?'Largest extra error':e.i+(e.i%256<128?' motion':' code')));options('domain',['Motion','Code','Equal weight']);options('period',['All visits','First 64 steps on return'])
function draw(){
 const t=+$('age').value,d=+$('domain').value,l=+$('tick').value,e=R[$('seed').value].scores[t].samples[$('sample').value],v=e.mask.map((x,i)=>x?-1:i).filter(i=>i>=0)
 const block=(names,p,y)=>table(['Model',...v.map(i=>'Channel '+(i+1))],[...p,y].map((z,j)=>[names[j]||'Target',...v.map(i=>F(z[i]))]))
 const ref=DATA.baseline[+$('seed').value].scores[t].samples.find(q=>q.i===e.i)
 const slow=ref?[...e.slow,ref.slow[1]]:e.slow,fast=ref?[...e.fast[l],ref.fast[l][2]]:e.fast[l]
 $('io').innerHTML='<h4>Block '+e.i+' · '+(e.i%256<128?'motion':'code')+'</h4>'+block(L,slow,e.target)+'<p>Visible at step '+(l+1)+' · '+e.truth[l].map((x,i)=>e.mask[i]?F(x):'?').join(' / ')+'</p>'+block(K,fast,e.truth[l].map(x=>x>=0?1:-1))+'<p>Pair after this step · '+e.state[l].map(F).join(' / ')+'<br>Teach internal values · '+e.hidden[l][0].map(F).join(' / ')+'</p>'
 function scores(key,names){let s=DATA.stats[key];return table(['Model','Error','Gain over row % [95% interval]','Positive runs'],names.map((name,i)=>{
 let m=d===2?(s.error[t][0][i]+s.error[t][1][i])/2:s.error[t][d][i],a=s.effect[t][d][i-1]
 return [name,F(m)+'<br><meter min="0" max="1.7" value="'+m+'"></meter>',i?a[0].toFixed(2)+' ['+a[1].toFixed(2)+', '+a[2].toFixed(2)+']':'Reference',i?a[3]+'/16':'—']
 }))}
 $('chart').innerHTML=scores(+$('period').value?'early':'visits',L);$('quick').innerHTML=scores(+$('period').value?'startfast':'fast',K)
}
for(const id of ['seed','age','tick','sample','domain','period'])$(id).onchange=draw
draw()
