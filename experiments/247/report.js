const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,W=['cycle','word','track','noise'],K=Object.keys(rows[0].cycle.models),f=x=>x.toFixed(4)
options('world',W);options('item',rows.map(r=>r.seed));options('pos',Array.from({length:12},(_,i)=>i+1))
function draw(){
let w=W[+$('world').value],r=rows[+$('item').value][w],i=+$('pos').value
$('demo').innerHTML='<svg width="100%" viewBox="0 0 620 108">'+r.prior[i].map((v,j)=>'<g transform="translate('+(155*j+3)+' 2)"><rect width="148" height="102" rx="7" fill="'+((v>=.5)===Boolean(r.inputs[i][8+j])?'#b6e9d5':'#fcd598')+'"/><text x="74" y="27" text-anchor="middle">'+(v*100).toFixed(1)+'%</text><text x="74" y="55" text-anchor="middle">Saved '+(v>=.5?1:0)+'</text><text x="74" y="84" text-anchor="middle">Observed '+r.inputs[i][8+j]+'</text></g>').join('')+'</svg><p>Raw history '+r.inputs[i].join('')+' · Next four actual readings '+r.truth[i].join('')+'</p>'+table(['Method','Key','Next','Second','Third','Fourth'],K.map(k=>[k,r.models[k].key[i],...r.models[k].prob[i].map(f)]))
$('stats').innerHTML=table(['Method','Next loss','Fourth loss','Used rows','Capacity'],K.map(k=>[k,...[0,3].map(j=>f(rows.reduce((s,v)=>s+v[w].models[k].bits[j],0)/rows.length)),(rows.reduce((s,v)=>s+v[w].models[k].used,0)/rows.length).toFixed(1),r.models[k].capacity]))
}
for(let id of ['item','world','pos'])$(id).onchange=draw;draw()
