const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={profile:'Profiles',frequency:'Frequency',additive:'Additive',given:'Given',direct:'Direct'},bits=x=>x.toString(2).padStart(4,'0');
function draw(){
let r=DATA.rows[$('seed').value],n=$('family').value,d=r[n].checks[+$('time').value],i=+$('item').value,a=r.a[i],b=r.b[i];
$('demo').innerHTML='<svg viewBox="0 0 620 120" width="100%">'+[r.tones,d.models.profile.codes[0],d.models.frequency.codes[0]].map((arr,j)=>'<text x="0" y="'+(j*31+46)+'">'+['Truth','Profiles','Frequency'][j]+'</text>'+arr.map((v,k)=>(j?'':'<text x="'+(110+k*32)+'" y="16">'+k+'</text>')+'<rect x="'+(105+k*32)+'" y="'+(25+j*31)+'" width="26" height="26" rx="3" fill="'+(v?'#00776f':'#676973')+'" stroke="'+([a,b].includes(k)?'#ef9921':'none')+'" stroke-width="3"/>').join('')).join('')+'</svg><p>Chords '+a+' and '+b+' in order. Key settings '+bits(a)+' → '+bits(b)+'. The drum sounds for true group pairs '+[0,1,2,3].filter(x=>r[n].rule>>x&1).map(x=>bits(x).slice(-2)).join(', ')+'.</p>'+table(['Model','Input pair','Drum probability','True drum'],Object.entries(names).map(([k,l])=>{let m=d.models[k];return [l,m.codes?m.codes[0][a]+' → '+m.codes[1][b]:a+' → '+b,m.outputs[i].toFixed(4),d.truth[i]]}));
$('stats').innerHTML=table(['Model',32,128,384,768],Object.entries(names).map(([k,l])=>[l,...r[n].checks.map((_,j)=>(DATA.rows.reduce((s,x)=>s+x[n].checks[j].models[k].error,0)/DATA.rows.length).toFixed(4))]));
}
for(let id of ['family','time','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
