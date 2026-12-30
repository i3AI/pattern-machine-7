const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Adaptive','Local','Fixed','Remote','Informed','Clean'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('world',['Probe','Motion']);options('sample',Array.from({length:12},(_,i)=>['Shared','Separate','Return'][Math.floor(i/4)]+' '+(i%4+1)))
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],b=+$('world').value?e.motion:e.probe
 const line=Array.from({length:192},(_,i)=>(2+3*i)+','+(110-100*r.log[64*i][8])).join(' ')
 $('plot').innerHTML='<svg viewBox="0 0 580 120" width="100%"><rect x="193" y="10" width="192" height="100" fill="#ecd8b8"/><polyline fill="none" stroke="teal" stroke-width="2" points="'+line+'"/><circle fill="#cb5621" r="5" cx="'+(2+3*Math.floor((e.t-12288)/64))+'" cy="'+(110-100*e.alpha)+'"/></svg>'
 $('info').textContent='Step '+e.t+' · last probe message '+vec(e.previous)+' · age '+e.age+' · scale '+F(r.decay[e.age-1])+' · motion weight '+F(e.alpha)+' · fixed '+F(r.fixed)
 $('bridge').innerHTML=table(['Motion','Translated','Actual delayed message'],[[vec(e.codes[0]),vec(e.codes[2]),vec(e.codes[1])]])
 $('pairs').innerHTML=table(['Reader path','Command and products','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('stats').innerHTML=table(['Mean squared error','Shared','Separate','Return'],K.map((k,i)=>[k,...[0,1,2].map(j=>F(R.reduce((s,x)=>s+x.score[j][i],0)/R.length))]))
}
for(const id of ['item','sample','world'])$(id).onchange=draw
draw()
