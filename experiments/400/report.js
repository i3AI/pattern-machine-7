const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Translated','Shuffled','Direct','Motion','Blind','Original'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['First','129th','Last','Worst translated']);options('world',['Probe','Motion'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],b=+$('world').value?e.motion:e.probe
 $('info').textContent='Step '+e.t+' · probe numbers shown for comparison only during transfer.'
 $('bridge').innerHTML=table(['Translator','Motion input','Predicted probe numbers','Actual probe numbers'],K.slice(0,2).map((k,i)=>[k,vec(e.codes[0]),vec(e.codes[2+i]),vec(e.codes[1])]))
 $('pairs').innerHTML=table(['Reader path','Command and products','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 const a=K.map((k,i)=>R.reduce((s,x)=>s+x.score[i],0)/R.length)
 $('stats').innerHTML=table(['Reader path','Selected run','Mean','Relative mean'],K.map((k,i)=>[k,F(r.score[i]),F(a[i]),'<div style="height:12px;background:teal;width:'+100*a[i]/Math.max(...a)+'%"></div>']))
 $('retention').textContent='Run '+r.seed+' · original early '+F(r.old)+' · late '+F(r.score[5])+' · allowed maximum '+F(Math.min(.75*r.score[4],1.25*r.old+.01))
}
for(const id of ['item','sample','world'])$(id).onchange=draw
draw()
