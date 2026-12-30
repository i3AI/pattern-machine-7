const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={first:'First',second:'Second',third:'Third',all:'Separate',joint:'Joint',flat:'Flat',given:'Given',oracle:'Oracle'};
function draw(){
let r=DATA.rows[$('seed').value],n=$('family').value,d=r[n],i=+$('item').value,raw=i.toString(4).padStart(3,'0'),keys=[...raw];
$('demo').innerHTML='<svg viewBox="0 0 440 130" width="100%">'+['first','all','joint','given'].map((k,j)=>'<text x="0" y="'+(j*32+22)+'">'+names[k]+'</text>'+d.models[k].code.map((x,t)=>'<g transform="translate('+(120+t*75)+','+(j*32)+')"><rect width="70" height="29" rx="4" fill="'+(x?'#00776f':'#676973')+'"/><text x="35" y="21" fill="white" text-anchor="middle">'+t+' → '+x+'</text></g>').join('')).join('')+'</svg><p>Raw keys '+keys.join(' → ')+' · true classes '+keys.map(x=>r.classes[x]).join('')+'.</p>'+table(['Method','Input','Group','Key 0','Key 1','Key 2','Key 3'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,m?m.inputs[i].toString(k==='flat'?4:2).padStart(3,'0'):raw,m?m.groups[i]:'—',...(m?m.outputs[i]:d.truth[i]).map(x=>x.toFixed(3))]}));
$('stats').innerHTML=table(['Method','Early','Late','Late surprise (bits)'],Object.entries(names).map(([k,l])=>[l,...['early','late','late'].map((w,j)=>(DATA.rows.reduce((s,x)=>s+x[n][w][j===2?'loss':'error'][k],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['family','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
