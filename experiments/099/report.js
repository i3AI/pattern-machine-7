const $=id=>document.getElementById(id),names={repeat:'Repeat',direct:'Direct',lower:'Parts',random:'Random',given:'Given',pair:'Pair'};
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
options('seed',DATA.rows.map(r=>r.seed));options('model',Object.values(names));$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const z=DATA.rows[$('seed').value],i=+$('item').value,m=z.models[Object.keys(names)[$('model').value]],a=m.outputs[i];
$('demo').innerHTML='<p>Source sensor '+(1+z.source[i])+'</p><svg viewBox="0 0 960 198" width="100%">'+a.map((p,j)=>'<g transform="translate('+20*j+' 0)">'+[z.sample[0][j],z.obs[i][j]].map((v,k)=>'<rect width="17" height="14" y="'+(165*k)+'" fill="'+(v?'#193943':'#ddd')+'"/>').join('')+(j===z.source[i]?'':'<rect width="17" y="'+(150-125*p)+'" height="'+125*p+'" fill="'+(j===m.choice[i]?'#be5918':'#007c72')+'"/><path stroke="black" stroke-width="3" d="M0 '+(150-125*z.truth[i][j])+'h17"/>')+'<text y="195" font-size="12">'+(j+1)+'</text></g>').join('')+'</svg>'+table(['Method','Choice','Forecast','True chance','Lamp'],Object.entries(names).map(([k,l])=>{let u=z.models[k],j=u.choice[i];return [l,j+1,u.outputs[i][j],z.truth[i][j],z.obs[i][j]]}));
$('stats').innerHTML=table(['Method','Error','Loss','Expected','Actual'],Object.entries(names).map(([k,l])=>[l,...['error','loss','hit','actual'].map(f=>(DATA.rows.reduce((s,v)=>s+v.models[k][f],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
