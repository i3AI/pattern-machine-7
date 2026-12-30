const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Scrambled','Given','All','Roles','Blind'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('world',['Shared','Separate'])
options('item',R.map(r=>r.seed))
options('sample',R[0].rows[0].examples.map((e,i)=>e.b+' · '+['first','worst A','worst B'][i%3]))
options('unit',Array.from({length:8},(_,i)=>'Device '+(i+1)))
options('task',['A · Dial','B · Background'])
function draw(){
 const h=+$('world').value,r=R[+$('item').value].rows[h],j=+$('unit').value,d=+$('task').value,e=r.examples[+$('sample').value]
 $('demo').textContent='Batch '+e.b+' · Group '+e.k+' · Push '+e.x[0][1]
 $('chart').innerHTML=r.overlap.map((a,i)=>'<p>'+K[i]+' · '+vec(a)+'</p><div style="background:#eee">'+a.map((v,k)=>'<div style="height:9px;width:'+100*v+'%;background:'+(k?'#b95818':'#14795c')+'"></div>').join('')+'</div>').join('')
 $('inputs').innerHTML=table(['Probe','Prediction','Reading'],e.cmd[j].map((x,i)=>[vec(x),F(e.forecast[j][i]),F(e.obs[j][i])]))+'<p>Local messages '+vec(e.local)+'</p><p>Compressed products '+vec(e.projected)+'</p>'
 $('pairs').innerHTML=table(['Reader','Prediction','Target','Squared error','Input including constant and push'],K.map((k,i)=>[k,F(e.pred[d][i]),F(e.truth[d]),F(e.loss[d][i]),vec(e.x[i])]))
 $('stats').innerHTML=table(['Model','Early A','Late A','Late B'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,a)=>s+(j?a.rows[h].late[j-1][i]:a.rows[h].early[i]),0)/R.length))]))
}
for(const id of ['world','item','unit','sample','task'])$(id).onchange=draw
draw()
