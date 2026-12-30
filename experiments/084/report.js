const $=id=>document.getElementById(id),names=['Adaptive','First only','Equal','Pair counts','Vector','Given rule'];
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('phase').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],e=d.examples[i*40+(+$('item').value)],u=d.phases[i];
$('demo').innerHTML='<svg viewBox="0 0 680 140" width="100%"><text x="1" y="15">1</text><text x="1" y="135">0</text><path stroke="#b2c4ce" d="M20 70H680"/><polyline fill="none" stroke="#077974" stroke-width="3" points="'+u.curve.map((v,j)=>(22+j*5.1)+','+(130-120*v)).join(' ')+'"/></svg><p>Tick '+e.t+' · '+(e.probe?'reserved':'training')+' · central lamp '+e.answer+' · adaptive weight on P '+e.weights[0]+'</p>'+table(['Color','Local P, Q','Vector P, Q','Actual P, Q'],e.ids.map((v,j)=>[v,e.local[j].join(', '),e.heads[j].join(', '),e.lights[j].join(', ')]))+table(['Model','Central forecast'],names.map((v,j)=>[v,e.out[j]]).concat([['P and Q tables',e.branches[0].join(', ')],['P and Q given rule',e.branches[1].join(', ')]]));
$('stats').innerHTML=table(['Model','Early accuracy','Early loss','Late accuracy','Late loss'],names.map((v,j)=>[v,...['early','earlyLoss','acc','loss'].map(k=>(r.reduce((s,z)=>s+z.phases[i][k][j],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','phase'])$(id).onchange=draw;
$('item').oninput=draw;draw();
