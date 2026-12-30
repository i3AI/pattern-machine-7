const $=id=>document.getElementById(id),names={learned:'Average',centroid:'Centroid',given:'Given',shuffled:'Shuffled',retrieval:'Retrieval',whole:'Whole',pair:'Pairwise',marginal:'Marginal'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),z=DATA.rows[$('seed').value],d=r[$('seed').value],m=d.models[Object.keys(names)[$('model').value]],a=m.outputs[i];
$('demo').innerHTML=table(['Button',...a.map((_,j)=>j+1)],[['Before',...z.before[0]],['After',...z.after[0]]])+'<svg viewBox="0 0 810 220" width="100%">'+a.map((v,h)=>[z.true,z.learned].map((g,j)=>'<rect x="'+(45*h+3)+'" y="'+(j*20)+'" width="39" height="17" fill="'+['#9f4528','#267269','#43559a'][g[h]]+'"/>').join('')+'<rect x="'+(h*45+4)+'" y="'+(190-140*v)+'" width="37" height="'+140*v+'" fill="'+(m.choice[i]===h?'#b8451d':d.mask[i][h]?'#babbbc':'#007c72')+'"/><path stroke="black" stroke-width="3" d="M'+(h*45+2)+' '+(190-140*d.truth[i][h])+'h41"/><text x="'+(h*45+22)+'" y="210" text-anchor="middle">'+(h+1)+'</text>').join('')+'</svg><p>Trials (button → lamp) '+d.mask[i].map((v,h)=>v?(h+1)+' → '+d.outputs[i][h]:'').filter(Boolean).join(', ')+'</p>'+table(['Method','Button','Forecast','True chance','Lamp'],Object.entries(names).map(([id,l])=>{let v=d.models[id],h=v.choice[i];return [l,h+1,v.outputs[i][h],d.truth[i][h],d.outputs[i][h]]}));
const e=z.mistake,ids=g=>g.map(j=>j+1).join(', ');
$('demo').innerHTML+='<p>'+(e?'Centroid first crossed parts at merge '+e.step+' with buttons ['+ids(e.left)+'] and ['+ids(e.right)+']. Squared distance between means was '+e.centroid.toFixed(3)+'. Average pair distance was '+e.average.toFixed(3)+', while a correct merge scored '+e.correct.toFixed(3)+'.':'Centroid made no cross-part merge in this run.')+'</p>';
$('stats').innerHTML=table(['Method','Error','Loss','Expected','Actual'],Object.entries(names).map(([id,l])=>[l,...['error','loss','success','real'].map(f=>(r.reduce((s,v)=>s+v.models[id][f],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
