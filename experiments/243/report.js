const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['road','stock','cycle','space'],K=Object.keys(rows[0].cycle.models),f=x=>x.toFixed(5)
options('world',W);$('world').value='2';options('item',rows.map(r=>r.seed));options('pos',Array.from({length:16},(_,i)=>i+1))
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],i=+$('pos').value,x=r.inputs[i],l=r.low[x>>4],v=r.low[x%16]
$('demo').innerHTML='<svg viewBox="0 0 600 100" width="100%">'+x.toString(2).padStart(8,'0').split('').map((b,j)=>'<rect x="'+(75*j+3)+'" y="3" width="68" height="48" rx="8" fill="'+(j<4?'#99dfcc':'#f9cf83')+'"/><text x="'+(75*j+37)+'" y="35" text-anchor="middle" font-size="24">'+b+'</text>').join('')+'<text x="150" y="80" text-anchor="middle">Older code '+l+'</text><text x="450" y="80" text-anchor="middle">Recent code '+v+'</text></svg><p>Combined code '+r.upper[l*4+v]+' · Actual next '+r.truth[i][0]+' · Actual fourth '+r.truth[i][1]+'</p>'+table(['Method','State','Next','Fourth'],K.map(k=>[k,r.models[k].state[i],...r.models[k].prob[i].map(f)]))
$('stats').innerHTML=table(['Method','Next bits','Fourth bits','Next squared error','Fourth squared error','Stored probabilities'],K.map(k=>[k,...['bits','mse'].flatMap(q=>[0,1].map(j=>f(rows.reduce((s,b)=>s+b[w].models[k][q][j],0)/rows.length))),r.models[k].entries]))
}
for(let id of ['item','world','pos'])$(id).onchange=draw;draw()
