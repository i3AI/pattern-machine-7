const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Matrix','Scalar','Local','Remote','Joint','Clean','Blind'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probe','Motion']);options('task',['Shared','Private']);options('sample',['First','Eighth','Last','Worst shared for Matrix','Worst private for Matrix'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],b=+$('world').value?e.motion:e.probe,j=+$('task').value
 $('info').textContent='Step '+e.t+' · previous '+vec(e.previous)+' · age '+e.age+' · scale '+F(r.decay[e.age-1])+' · scalar weight '+F(r.scalar)
 $('bridge').innerHTML=table(['Motion','Translated','Delayed probe message'],[[vec(e.codes[0]),vec(e.codes[2]),vec(e.codes[1])]])
 $('pairs').innerHTML=table(['Method','Message','Command and products','Prediction','Target'],K.map((k,i)=>[k,i===6?'None':vec(e.combined[i]),vec(e.inputs[j][i].slice(0,i===6?1:3)),F(e.pred[j][i]),F(e.target[j])]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 const a=K.map((k,i)=>R.reduce((s,x)=>s+x.score[j][i],0)/R.length)
 $('stats').innerHTML=table(['Model','Shared','Private','Selected question'],K.map((k,i)=>[k,...[0,1].map(h=>F(R.reduce((s,x)=>s+x.score[h][i],0)/R.length)),'<div style="height:12px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
}
for(const id of ['item','sample','world','task'])$(id).onchange=draw
draw()
