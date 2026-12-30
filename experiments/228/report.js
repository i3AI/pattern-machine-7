const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const rows=DATA.rows,K=Object.keys(rows[0].models),f=x=>x.toFixed(5)
options('item',rows.map(r=>r.world));options('phase',['Initial','Changed','Return']);options('h',[1,2,3,4,5,6]);$('h').value='5'
function draw(){
let r=rows[+$('item').value],p=+$('phase').value,h=+$('h').value,t=+$('state').value,ph=r.phases[p],sizes=r.models.revised.stages[p].sizes
$('demo').innerHTML='<svg viewBox="0 0 700 155" width="100%">'+sizes.map((v,j)=>{let y=125-94*v/Math.max(...sizes);return '<rect x="'+(j*100+15)+'" width="70" y="'+y+'" height="'+(125-y)+'" fill="'+(j===h+1?'#e69345':'#68bfaf')+'"/><text x="'+(j*100+50)+'" y="'+(y-6)+'" text-anchor="middle">'+v+'</text><text x="'+(j*100+50)+'" y="146" text-anchor="middle">'+j+' left</text>'}).join('')+'</svg><p>Six example rewards here · '+ph.labels[t].join(' ')+' · New final reward here '+f(ph.goals[t][0])+'</p>'+table(['Method','Group','Predicted A / B','Pick','Actual A / B'],K.map(k=>{let e=r.models[k].stages[p].examples[h],g=e.mapping[t];return [k,1+g,e.q[g].map(f).join(' / '),'AB'[e.action[t]],e.target[t].map(f).join(' / ')]}))
$('stats').innerHTML=table(['Method','Total terms','Build scans included','Stored','Lost reward'],K.map(k=>{let m=r.models[k];return [k,m.cost,m.scans,m.stored,f(m.change)]}))
}
function resetState(){options('state',Array.from({length:rows[+$('item').value].n},(_,i)=>i+1));draw()}
$('item').onchange=resetState;for(let id of ['phase','state','h'])$(id).onchange=draw;resetState()
