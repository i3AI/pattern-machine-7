const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='0';
const names={repeat:'Repeat',counts:'Counts',simple:'Simple',given:'Given',givenCounts:'Given counts',recode:'Recode',substitute:'Substitute',direct:'Direct',pooled:'Pooled'};
function draw(){
let n=$('family').value,r=DATA.rows[$('seed').value][n],i=+$('item').value;
if(+$('key').value>=r.n||$('key').sizeN!==r.n){options('key',Array.from({length:r.n},(_,i)=>i));$('key').sizeN=r.n}
let j=+$('key').value,keys=r.test[i],p=r.truth[i],list=[['truth','Truth'],...Object.entries(names)];
$('demo').innerHTML='<p>Keys '+keys.join(' → ')+' · true classes '+keys.map(x=>r.classes[x]).join('')+' · '+r.seen+' distinct histories in practice.</p><svg viewBox="0 0 630 360" width="100%">'+list.map(([k,l],y)=>'<text x="0" y="'+(y*36+24)+'">'+l+'</text>'+(k==='truth'?p:r.models[k].outputs[i]).map((v,x)=>'<rect x="'+(130+x*490/r.n)+'" y="'+(y*36+34-v*r.n*10)+'" width="'+(490/r.n-2)+'" height="'+v*r.n*10+'" fill="'+(x===j?'#c25424':'#00776f')+'"/>').join('')).join('')+'</svg>'+table(['Model','Input','Group or row','Chance of key '+j,'True chance'],Object.entries(names).map(([k,l])=>{let m=r.models[k];return [l,m.inputs?m.inputs[i].toString(2).padStart(3,'0'):k==='direct'?keys.join(' '):'All keys',m.labels[i],m.outputs[i][j].toFixed(4),p[j].toFixed(4)]}));
$('stats').innerHTML=table(['Method','Total variation','Key agreement'],Object.entries(names).map(([k,l])=>[l,...['tv','agreement'].map(w=>r.models[k][w]==null?'—':(DATA.rows.reduce((s,x)=>s+x[n].models[k][w],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['family','seed','key'])$(id).onchange=draw;
$('item').oninput=draw;draw();
