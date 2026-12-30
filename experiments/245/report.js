const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(5)
options('item',rows.map(r=>r.seed));options('pos',Array.from({length:16},(_,i)=>i+1));options('question',['Next','Fourth']);options('role',['Recent','Older'])
function draw(){
let r=rows[+$('item').value],i=+$('pos').value,d=+$('question').value,role=+$('role').value?'older':'recent',x=r.inputs[i],v=role==='older'?x>>4:x%16
$('demo').innerHTML='<p>History '+x.toString(2).padStart(8,'0')+' · Observed '+r.truth[i][d]+'</p><svg width="100%" viewBox="0 0 640 100">'+r.maps[role][d].map((g,j)=>'<g transform="translate('+(80*(j%8)+3)+' '+(50*Math.floor(j/8)+3)+')"><rect width="74" height="44" rx="5" stroke="'+(v===j?'#102735':'none')+'" stroke-width="3" fill="'+['#a0ded1','#fed796','#cbbced','#add6f7'][g]+'"/><text x="37" y="26" text-anchor="middle">'+j.toString(2).padStart(4,'0')+'</text></g>').join('')+'</svg>'+table(['Method','Message','Probability of one'],K.map(k=>{let m=r.models[k][d];return [k,m.code[i],f(m.prob[i])]}))
$('stats').innerHTML=table(['Method','Next','Fourth'],K.map(k=>[k,...[0,1].map(j=>f(rows.reduce((s,v)=>s+v.models[k][j].bits,0)/rows.length))]))
}
for(let id of ['item','pos','question','role'])$(id).onchange=draw;draw()
