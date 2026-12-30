const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(4),binary=v=>v.toString(2).padStart(4,'0')
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:7},(_,i)=>i+1))
function draw(){
let r=rows[+$('item').value],i=+$('pos').value,frames=r.frames[i].concat([r.frames[i+1][0]])
$('demo').innerHTML='<svg width="100%" viewBox="0 0 648 208"><rect x="240" y="2" width="200" height="200" fill="#ffeed0"/>'+frames.map((a,h)=>'<text x="12" y="'+(27+h*40)+'">'+h+'</text>'+a.map((v,j)=>'<rect x="'+(44+50*j)+'" y="'+(9+h*40)+'" width="42" height="26" rx="7" fill="'+(v?'#007b71':'#d6dee0')+'"/>').join('')).join('')+'<path d="M440 0 V205" stroke="#ef8229" stroke-width="4"/></svg><p>Initial patterns · '+r.inputs[i].map(binary).join(' / ')+' · Estimated move probability '+f(r.rate)+'</p>'+table(['Method','Codes left / middle / right','Crossings','Cars left'],[['Observed','—',r.flow[i],r.number[i]],...K.map(k=>{let m=r.models[k];return [k,m.mapping?r.inputs[i].map(v=>m.mapping[v]).join(' / '):'Full road',f(m.flow[i]),f(m.number[i])]} )])
$('stats').innerHTML=table(['Method','Crossing error','Count error','Capacity','Seen'],K.map(k=>[k,...['flowMSE','countMSE'].map(q=>f(rows.reduce((s,r)=>s+r.models[k][q],0)/rows.length)),r.models[k].size||'—',r.models[k].seen||'—']))
}
for(let id of ['item','pos'])$(id).onchange=draw;draw()
