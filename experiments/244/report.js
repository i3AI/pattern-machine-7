const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(5)
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:16},(_,i)=>i+1));options('question',['Next','Fourth'])
function draw(){
let r=rows[+$('item').value],i=+$('pos').value,d=+$('question').value
$('demo').innerHTML='<p>Input '+r.inputs[i].toString(2).padStart(8,'0')+' · Outcome '+r.truth[i][d]+'</p>'+table(['Method','Code','Learned','Perfect for this code'],K.map(k=>{let m=r.models[k][d];return [k,m.codes[i],m.calibrated===null?'—':f(m.observed[i]),f(m.prob[i])]}))
const avg=(k,c)=>rows.reduce((s,x)=>s+x.models[k][d][c],0)/rows.length
$('stats').innerHTML='<svg width="100%" viewBox="0 0 630 248">'+K.map((k,j)=>'<text x="0" y="'+(j*31+21)+'">'+k+'</text><rect x="100" y="'+(j*31+4)+'" width="'+(500*avg(k,'bits'))+'" height="21" fill="'+(k==='pair'?'#ec9a4b':'#4ab89d')+'"/>').join('')+'</svg>'+table(['Method','Perfect readout','Estimated readout'],K.map(k=>[k,f(avg(k,'bits')),r.models[k][d].calibrated===null?'—':f(avg(k,'calibrated'))]))
}
for(let id of ['item','pos','question'])$(id).onchange=draw;draw()
