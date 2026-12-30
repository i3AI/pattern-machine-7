const $=id=>document.getElementById(id),names={repeat:'Repeat',direct:'Direct',constrained:'Constrained',frozen:'Frozen',random:'Random',given:'Given'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const r=DATA.rows[$('seed').value],w=$('world').value,i=+$('item').value,z=r[w].steps[i],m=z.models[Object.keys(names)[$('model').value]],a=m.outputs;
let h=z.models.repeat.outputs.findIndex((v,j)=>j!==r.source&&v!==z.models.direct.outputs[j]);
if(h<0)h=(r.source+1)%48;
$('demo').innerHTML='<p>Source sensor '+(1+r.source)+' · '+z.t+' observations · target '+(1+h)+'</p><svg viewBox="0 0 960 198" width="100%">'+a.map((p,j)=>'<g transform="translate('+20*j+' 0)">'+[z.last[j],z.obs[j]].map((v,k)=>'<rect width="17" height="14" y="'+(165*k)+'" fill="'+(v?'#193943':'#ddd')+'"/>').join('')+(j===r.source?'':'<rect width="17" y="'+(150-125*p)+'" height="'+125*p+'" fill="'+('#007c72')+'"/><path stroke="black" stroke-width="3" d="M0 '+(150-125*z.truth[j])+'h17"/>')+'<text y="195" font-size="12">'+(j+1)+'</text></g>').join('')+'</svg>'+table(['Method','Target','Forecast','True chance','Lamp'],Object.entries(names).map(([k,l])=>[l,h+1,z.models[k].outputs[h],z.truth[h],z.obs[h]]));
$('stats').innerHTML=table(['Method','0–40','48–88','96–136','144–184','Loss'],Object.entries(names).map(([k,l])=>[l,...['early','late','back','end','late'].map((f,j)=>(DATA.rows.reduce((s,v)=>s+v[w][f][k][j===4?'loss':'error'],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['world','seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
