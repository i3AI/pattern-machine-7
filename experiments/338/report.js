const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Split','Random','Known','Label','Field'],W=['++','+−','−+','−−'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['Practice ++','Practice +−','Practice −+','Frozen first','Largest frozen Split loss','Largest frozen Split gain over Random','Late −−','Return ++','Return +−','Return −+']);$('sample').value='3';options('model',K);options('period',['Frozen −−','Practice ++','Practice +−','Practice −+','First −−','Late −−','Return ++','Return +−','Return −+'])
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('sample').value],j=+$('model').value,v=+$('period').value
 $('demo').textContent='Practice clock '+(e.t+1)+'. Actual '+W[e.pair]+'. '+K[j]+' used '+W[e.label[j]]+'. Updates assigned to −− before testing: '+r.pre[j]+'.'
 const vectors=[e.goal,e.truth,e.pred[j]],colors=['#415780','#008579','#c45418'],scale=77/Math.max(...vectors.map(a=>Math.hypot(...a)))
 $('plot').innerHTML='<svg viewBox="0 0 420 185" width="100%" style="max-width:560px" role="img" aria-label="Goal and positive pulse displacements"><circle cx="95" cy="92" r="'+scale+'" fill="none" stroke="#a6b3be"/>'+vectors.map(([x,y],i)=>'<g transform="translate(95 92) rotate('+(-Math.atan2(y,x)*180/Math.PI)+')"><path stroke="'+colors[i]+'" stroke-width="3" d="M0 0 H'+scale*Math.hypot(x,y)+'"/><path fill="'+colors[i]+'" transform="translate('+scale*Math.hypot(x,y)+' 0)" d="M0 0L-10 -5V5Z"/></g><text x="195" y="'+(58+i*32)+'" fill="'+colors[i]+'">'+['Goal','Actual positive pulse',K[j]+' prediction'][i]+'</text>').join('')+'</svg>'
 $('pairs').innerHTML=table(['Method','Predicted movement','Pulse','Regret'],K.map((k,i)=>[k,vec(e.pred[i]),e.choice[i],F(e.loss[i])]))
 $('inputs').innerHTML=table(['Input or output','Numbers'],[['Mixed sensors',vec(e.x)],...e.inputs[j].flatMap((x,i)=>[['Region '+(i+1),vec(x)],['Message '+(i+1),vec(e.msg[j][i])]]),['Next prediction',vec(e.near[j])],['Actual next',vec(e.actual)]])
 $('stats').innerHTML=table(['Method','Regret','Sensor error','All tests passed'],K.map((k,i)=>[k,...[0,1].map(h=>F(R.reduce((s,t)=>s+(v?t.windows[v-1]:t.frozen)[i][h],0)/R.length)),R.filter(t=>t.passes[i]).length+'/20']))
}
for(const id of ['item','sample','model','period'])$(id).onchange=draw
draw()
