const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Transport','Align','Archive','Fixed','Full'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('width',[6,3]);options('step',[1,3,6,12]);$('step').value='3';options('skill',['First','Newest']);options('sample',['First','Largest Transport error'])
function draw(){
 const w=+$('width').value,i=[0,2,5,11][+$('step').value],j=+$('skill').value?i:0,r=R[+$('item').value].conditions[w],e=r.examples.filter(a=>a.step===i&&a.skill===j)[+$('sample').value]
 $('demo').textContent='Device '+(j+1)+' after learning '+(i+1)+'. Panel '+(e.t+1)+'. Sensors ['+vec(e.x)+']. Forces ['+vec(e.force)+'].'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared error'],K.map((k,h)=>[k,F(e.pred[h]),F(e.truth),F(e.loss[h])]))
 $('inputs').innerHTML=table(['Model','Message'],K.map((k,h)=>[k,vec(e.codes[h])]))
 const avg=f=>R.reduce((s,a)=>s+f(a.conditions[w]),0)/R.length
 $('stats').innerHTML=table(['Method','Selected device and step','First three at acquisition','First three at end','All twelve'],K.map((k,h)=>[k,F(avg(a=>a.errors[i][h][j])),...['initial','first','total'].map(t=>{const a=avg(r=>r[t][h]);return F(a)+(t==='total'?'<div style="height:7px;background:#11867e;width:'+a*2200+'px"></div>':'')})]))
}
for(const id of ['item','sample','width','step','skill'])$(id).onchange=draw
draw()
