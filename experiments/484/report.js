const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,F=x=>x.toFixed(3),K=['Local','Average','Linear','Copy'],L=['Forecast 4','History 4','Random 4','Means 4','Full history','Full forecast','Constant']
options('run',R.map(r=>r.seed));options('sample',R[0].samples.map(e=>e.t+(e.t<6144?' motion':' code')));options('channel',[1,2,3,4,5,6,7,8]);options('window',['First tails','Return tails','Early returns']);options('order',['Original','Shuffled'])
function stat(f){let a=R.map(f),m=a.reduce((s,v)=>s+v,0)/20,d=Math.sqrt(a.reduce((s,v)=>s+(v-m)**2,0)/20);return F(m)+' ± '+F(d)+'<br><meter min="0" max="1.55" value="'+m+'"></meter>'}
function draw(){
 const e=R[$('run').value].samples[$('sample').value],c=+$('channel').value,w=+$('window').value,o=+$('order').value
 $('io').innerHTML='<p>Two prior readings<br>'+e.input.slice(0,8).map(F).join(' / ')+'<br>'+e.input.slice(8).map(F).join(' / ')+'</p>'+table(['Forecast','Next','Four-step mean','Next squared','Mean squared'],[...e.pred,e.input.slice(8).concat(e.input.slice(8)),e.target].map((p,j)=>[K[j]||'Target',...[0,8,16,24].map(i=>i>=16&&j==3?'—':F(p[i+c]))]))+'<p>Forecast 4 message · '+e.code.map(F).join(' / ')+'</p>'+table(['Reader','Change size'],[...e.answer,e.truth].map((p,j)=>[L[j]||'Target',F(p[c])]))
 $('graph').innerHTML=table(['Model','Motion next','Motion mean','Code next','Code mean'],K.map((k,j)=>[k,...[0,1,2,3].map(i=>stat(r=>r[w===2?'early':'tail'][o][(w===1?2:0)+(i>>1)][i%2][j]))]))
 $('answers').innerHTML=table(['Reader','Motion','Code'],L.map((k,j)=>[k,...[0,1].map(i=>stat(r=>r.q[i][j]))]))
}
for(const id of ['run','sample','channel','window','order'])$(id).onchange=draw
draw()
