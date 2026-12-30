const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Passive','Probe','Mixed','Fixed','Oracle'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', '),L=['Motor A','Motor B','Independent device']
options('item',R.map(r=>r.seed))
options('motor',L)
options('policy',K)
options('sample',['First','256','1001','Last','Worst Probe on A'])
function draw(){
 const r=R[+$('item').value],d=+$('motor').value,j=+$('policy').value,e=r.examples[+$('sample').value],m=Math.max(...r.traces.slice(0,2).flatMap(a=>a.map(t=>t.score[d])))
 $('demo').textContent='Stream trial '+e.t+' · Motor command '+F(e.cmd)+' · Correct answer '+F(e.truth[d])+' · Chart maximum '+F(m)
 $('chart').innerHTML='<svg viewBox="0 0 640 180" width="100%" role="img" aria-label="Prediction errors after choosing commands"><rect x="384" width="256" height="180" fill="#ddd"/>'+[0,1].map(k=>'<polyline fill="none" stroke="'+(k?'#14664b':'#c45a16')+'" stroke-width="1.7" points="'+r.traces[k].map((t,i)=>4*i+','+(178-174*t.score[d]/m)).join(' ')+'"/>').join('')+'</svg>'
 $('inputs').innerHTML='<p>'+K[j]+' · Independent command '+vec(e.query)+'</p>'+table(['Probe command','Average model','Reading'],e.commands[j].map((x,i)=>[vec(x),F(e.base[j][i]),F(e.measured[j][i])]))
 $('pairs').innerHTML=table(['Policy','Prediction','Target','Squared error','Command energy'],K.map((k,i)=>[k,F(e.pred[i][d]),F(e.truth[d]),F(e.loss[i][d]),F(e.commands[i][7].reduce((s,x)=>s+x*x,0))]))
 $('stats').innerHTML=table(['Policy',...L],K.map((label,i)=>[label,...L.map((_,j)=>F(R.reduce((s,a)=>s+a.score[i][j],0)/R.length))]))
}
for(const id of ['item','motor','sample','policy'])$(id).onchange=draw
draw()
