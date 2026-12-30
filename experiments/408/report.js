const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Selected','Proposed','Single','Exact','Wrong','Blind'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('mode',['Switching','Fixed','Unrelated']);options('world',['Probe','Motion']);options('sample',['First','513th','Last','Worst Selected'])
function draw(){
 const r=R[$('item').value],j=+$('mode').value,c=r.cases[j],e=r.examples[$('sample').value],b=e.sensors[$('world').value]
 $('info').textContent='True delays '+(j===2?'none':r.truth.slice(0,2-j).join(', '))+' · proposed '+c.delays.join(', ')+' · kept '+(c.width===2?'both':c.width===1?c.first:'none')
 $('plot').innerHTML='<svg viewBox="0 0 420 115" width="100%">'+c.curve.map((x,i)=>{const h=90*x/Math.max(...c.curve);return '<rect x="'+20*i+'" y="'+(93-h)+'" width="16" height="'+h+'" fill="'+(c.delays.includes(i*8)?'#be5724':'teal')+'"/><text font-size="9" x="'+20*i+'" y="108">'+8*i+'</text>'}).join('')+'</svg>'
 $('bridge').innerHTML=table(['Validation error','Zero','One','Two'],[['Mean squared',...c.scores.map(F)]])
 const [x,y,z,p,v,h]=c.sample
 $('check').innerHTML=table(['Map','Input','Forecast','Observed'],[['Best single',vec(x),vec(y),vec(v)],...[0,1].map(i=>[c.delays[i],vec(z[i]),vec(p[i]),vec(v)])])
 $('time').textContent='Step '+e.t+' · switch '+e.sign+' · future '+e.future+' · candidate errors '+vec(e.cost)
 $('pairs').innerHTML=table(['Reader','Command and product','Prediction','Target'],K.map((k,i)=>[k,vec(e.inputs[i]),F(e.pred[i]),F(e.target)]))
 $('maps').innerHTML=table(['Translation','Motion input','Predicted pair','Observed'],e.pairs.flatMap(([a,d],i)=>a.map((x,j)=>[['Single','Proposed','Exact','Wrong'][i],vec(x),vec(d[j]),vec(e.observed)])))
 $('ins').innerHTML=table(['Sensor','First input','Prediction','Reading'],b.x.map((x,i)=>[i+1,vec(x),vec(b.local[i]),vec(b.y[i])]))+table(['Sources','Predicted followers','Observed followers'],[[vec(b.z.slice(0,4)),vec(b.upper),vec(b.z.slice(4))]])
 $('stats').innerHTML=table(['Method','Mean squared error'],K.map((k,i)=>[k,F(R.reduce((s,x)=>s+x.score[i],0)/R.length)]))
}
for(const id of ['item','sample','world','mode'])$(id).onchange=draw
draw()
