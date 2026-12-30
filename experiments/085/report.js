const $=id=>document.getElementById(id),names=['Update both','Protected','Shared','Recent','Given difference','Four rules'];
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('phase').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],e=d.examples[i*40+(+$('item').value)],u=d.phases[i];
$('demo').innerHTML='<svg viewBox="0 0 680 140" width="100%"><text x="1" y="15">1</text><text x="1" y="135">0</text><path stroke="#b2c4ce" d="M20 70H680"/><polyline fill="none" stroke="#077974" stroke-width="3" points="'+u.curve[$('trace').value].map((v,j)=>(22+j*5.1)+','+(130-120*v)).join(' ')+'"/></svg><p>Tick '+e.t+' · '+(e.probe?'reserved':'training')+' · central lamp '+e.answer+' · selected weight on P '+e.weights[$('trace').value]+'</p>'+table(['Color','Local P, Q','Actual P, Q'],e.ids.map((v,j)=>[v,e.local[j].join(', '),e.lights[j].join(', ')]))+table(['Model','Central forecast'],names.map((v,j)=>[v,e.out[j]]).concat([['Selected P and Q forecasts',e.branches[$('trace').value].join(', ')],['Four weights (difference P, Q then equality P, Q)',e.four.join(', ')]]));
$('stats').innerHTML=table(['Model','Early accuracy','Early loss','Late accuracy','Late loss'],names.map((v,j)=>[v,...['early','earlyLoss','acc','loss'].map(k=>(r.reduce((s,z)=>s+z.phases[i][k][j],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','phase','trace'])$(id).onchange=draw;
$('item').oninput=draw;draw();
