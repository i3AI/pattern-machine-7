const $=id=>document.getElementById(id),names={center:'Center',around:'Neighbors',history:'History',lower:'Four small',fixed:'Fixed',direct:'Direct',raw:'All lights'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const rows=DATA.rows.map(r=>r[$('world').value]),d=rows[$('seed').value],k=Object.keys(names)[$('model').value],b=+$('block').value,m=d.models[k];
function grid(a){
let svg='<svg viewBox="0 0 240 240" width="32%">';
for(let i=0;i<a.length;i++)for(let j=0;j<16;j++){
let v=(a[i][j]+1)/2;
svg+='<rect x="'+(20*(i%12)+5*(j%4))+'" y="'+(20*Math.floor(i/12)+5*Math.floor(j/4))+'" width="5" height="5" fill="rgb('+[22+228*v,50+162*v,76+8*v].map(Math.round).join(',')+')"/>';
}
return svg+'<rect x="'+(20*(b%12))+'" y="'+(20*Math.floor(b/12))+'" width="20" height="20" fill="none" stroke="#ff3d42" stroke-width="2"/></svg>';
}
$('demo').innerHTML=grid(d[$('frame').value])+grid(m.outputs)+grid(d.targets)+'<p>Square '+b+' · first input '+d.inputs[b][0]+' · actual '+d.targets[b][0]+'</p>'+table(['Model','Light forecast','Summary forecast','Actual summary'],Object.entries(names).map(([id,l])=>[l,d.models[id].outputs[b][0],d.models[id].scalar[b],d.truth[b]]))+(m.weights.length?'<p>Effective weights in this square</p>'+table(['Left','2','3','Right'],[0,4,8,12].map(i=>m.weights.slice(i,i+4).map(x=>x.toFixed(3)))):'<p>This model keeps multiple inputs per square.</p>');
$('stats').innerHTML=table(['Method','Accuracy','Skill','Summary error'],Object.entries(names).map(([id,l])=>[l,...['accuracy','skill','closure'].map(f=>(rows.reduce((s,v)=>s+v.models[id][f],0)/rows.length).toFixed(4))]));
}
for(let id of ['world','model','seed','frame'])$(id).onchange=draw;
$('block').oninput=draw;draw();
