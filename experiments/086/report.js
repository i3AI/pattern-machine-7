const $=id=>document.getElementById(id),names=['With memory','Current','Saved','Direct','Raw','Informed'];
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('phase').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],e=d.examples[i*28+(+$('item').value)],u=d.phases[i];
$('demo').innerHTML='<svg viewBox="0 0 680 140" width="100%"><text x="1" y="15">1</text><text x="1" y="135">0</text><path stroke="#b2c4ce" d="M20 70H680"/><polyline fill="none" stroke="#077974" stroke-width="3" points="'+u.curve.map((v,j)=>(22+j*5.1)+','+(130-120*v)).join(' ')+'"/></svg><p>Tick '+e.t+' · '+(e.probe?'reserved':'training')+' · input '+e.ids.join(' and ')+' · actual lamp '+e.answer+' · saved weight '+e.weight+'</p><svg viewBox="0 0 768 60" width="100%">'+[e.current,e.saved].map((row,j)=>row.map((v,h)=>'<rect x="'+(24*h+1)+'" y="'+(j*30+2)+'" width="22" height="26" fill="'+(v?'#006e6a':'#394865')+'" stroke="'+(e.ids.includes(h)?'#fa9f30':'none')+'" stroke-width="3"/><text text-anchor="middle" fill="white" x="'+(24*h+12)+'" y="'+(j*30+20)+'" font-size="12">'+h+'</text>').join('')).join('')+'</svg>'+table(['Method','Chance on'],names.map((v,j)=>[v,e.out[j]]));
$('stats').innerHTML=table(['Model','Early accuracy','Early loss','Late accuracy','Late loss'],names.map((v,j)=>[v,...['early','earlyLoss','acc','loss'].map(k=>(r.reduce((s,z)=>s+z.phases[i][k][j],0)/r.length).toFixed(4))]));
}
for(let id of ['world','seed','phase'])$(id).onchange=draw;
$('item').oninput=draw;draw();
