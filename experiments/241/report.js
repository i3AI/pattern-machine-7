const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(4)
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:8},(_,i)=>i+1))
function draw(){
let base=rows[+$('item').value],r=base,i=+$('pos').value,frames=r.frames.slice(8*i,8*i+9),mid=r.inputs[i][1]
$('demo').innerHTML='<svg width="100%" viewBox="0 0 768 270"><rect x="268" y="0" width="240" height="270" fill="#ffeed0"/>'+frames.map((a,h)=>'<text x="12" y="'+(20+h*30)+'">'+h+'</text>'+a.map((v,j)=>'<rect x="'+(30+30*j)+'" y="'+(5+h*30)+'" width="26" height="19" rx="5" fill="'+(v?'#007b71':'#d6dee0')+'"/>').join('')).join('')+'<path d="M508 0 V270" stroke="#ef8229" stroke-width="4"/></svg><p>Old grouping of middle input '+mid.toString(2).padStart(8,'0')+' → lower codes '+base.lower[mid>>4]+' and '+base.lower[mid%16]+' → upper code '+r.models.update.mapping[mid]+'</p><p>Balance starts at '+f(r.estimated[i])+' (actual '+r.raw[i]+'), adds '+f(r.inflow[i])+' and subtracts '+f(r.models.update.flow[i])+'.</p>'+table(['Method','Left / middle / right','Crossings','Cars left'],[['Observed','—',r.flow[i],r.number[i]],...K.map(k=>{let m=r.models[k];return [k,m.mapping?r.inputs[i].map(v=>m.mapping[v]).join(' / '):'Full road',f(m.flow[i]),f(m.number[i])]} )])
$('stats').innerHTML=table(['Method','Crossing error','Count error','Entries'],K.map(k=>[k,...['flowMSE','countMSE','seen'].map(q=>q==='seen'&&k==='physics'?'—':f(rows.reduce((s,v)=>s+v.models[k][q],0)/rows.length))]))
}
for(let id of ['item','pos'])$(id).onchange=draw;draw()
