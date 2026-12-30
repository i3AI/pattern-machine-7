const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].steps[0].models),f=x=>x.toFixed(4)
options('item',rows.map(r=>r.seed));options('pos',rows[0].steps.map((_,i)=>(i+1)+(i<2?' · light':i<8?' · busy':' · return')))
function draw(){
let i=+$('pos').value,r=rows[+$('item').value].steps[i],frames=r.frames,mid=r.inputs[1]
$('demo').innerHTML='<svg width="100%" viewBox="0 0 768 270"><rect x="268" y="0" width="240" height="270" fill="#ffeed0"/>'+frames.map((a,h)=>'<text x="12" y="'+(20+h*30)+'">'+h+'</text>'+a.map((v,j)=>'<rect x="'+(30+30*j)+'" y="'+(5+h*30)+'" width="26" height="19" rx="5" fill="'+(v?'#007b71':'#d6dee0')+'"/>').join('')).join('')+'<path d="M508 0 V270" stroke="#ef8229" stroke-width="4"/></svg>'+'<p>Middle pattern '+mid.toString(2).padStart(8,'0')+' · Initial lower codes '+r.lower[mid>>4]+' / '+r.lower[mid%16]+' · Recall uses '+r.choice+'</p>'+table(['Method','Left / middle / right','Crossings','Cars left'],[['Observed','—',r.flow,r.number],...K.map(k=>[k,r.models[k].codes.join(' / '),f(r.models[k].flow),f(r.models[k].number)])])
const avg=(k,j,fn)=>rows.reduce((s,v)=>s+fn(v.steps[j].models[k]),0)/rows.length
$('stats').innerHTML='<svg width="100%" viewBox="0 0 720 220"><rect x="120" width="360" height="196" fill="#e9efee"/>'+['upper','fresh','count'].map((k,z)=>'<polyline stroke="'+['#009d85','#d47327','#1a3b6d'][z]+'" fill="none" stroke-width="3" points="'+rows[0].steps.map((_,j)=>[j*60+30,195-60*avg(k,j,m=>m.total)].join(',')).join(' ')+'"/>').join('')+rows[0].steps.map((_,j)=>'<text x="'+(j*60+30)+'" y="215" text-anchor="middle" fill="'+(j===i?'#c34300':'#123')+'">'+(j+1)+'</text>').join('')+'</svg>'+table(['Method','Crossing error','Count error','Combined','Entries'],K.map(k=>[k,...[m=>m.error[0],m=>m.error[1],m=>m.total,m=>m.seen].map(fn=>f(avg(k,i,fn)))]))
}
for(let id of ['item','pos'])$(id).onchange=draw;draw()
