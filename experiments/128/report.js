const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));$('item').value='7';
const names={repeat:'Repeat',lower:'Lower',counts:'Counts',flat:'Flat',raw:'Raw',given:'Given',oracle:'Oracle'};
function draw(){
let r=DATA.rows[$('seed').value],n=$('family').value,d=r[n],e=d.examples[+$('item').value],keys=[...e.raw.toString(4).padStart(3,'0')].map(Number),sent=e.sent.toString(2).padStart(3,'0'),truth=keys.map(v=>r.classes[v]).join('');
$('demo').innerHTML='<svg viewBox="0 0 460 149" width="100%">'+[keys,keys.map(v=>e.g[v]),[...sent],[...truth]].map((row,j)=>'<text x="0" y="'+(j*37+22)+'">'+['Keys','Current groups','Sent bits','True classes'][j]+'</text>'+row.map((x,k)=>'<g transform="translate('+(160+k*95)+','+(j*37)+')"><rect width="88" height="32" rx="4" fill="'+(j===0?'#384155':+x?'#00776f':'#676973')+'"/><text x="44" y="21" fill="white" text-anchor="middle">'+x+'</text></g>').join('')).join('')+'</svg><p>Prediction '+e.step+' · next key observed '+e.next+'. The current key maps to '+e.g[keys[2]]+'. Lower predicts the next key from that group.</p>'+table(['Method','Input','Key 0','Key 1','Key 2','Key 3'],Object.entries(names).map(([k,l])=>[l,({repeat:sent+' → '+e.u,lower:keys[2]+' → '+e.g[keys[2]],counts:sent,flat:keys.join('')+' → '+e.f,raw:keys.join(''),given:truth+' → '+e.h,oracle:truth})[k],...e.pred[k].map(x=>x.toFixed(3))]));
$('stats').innerHTML=table(['Method','Early','Late','Late surprise (bits)'],Object.entries(names).map(([k,l])=>[l,...['early','late','late'].map((w,j)=>(DATA.rows.reduce((s,x)=>s+x[n][w][j===2?'loss':'error'][k],0)/DATA.rows.length).toFixed(5))]));
}
for(let id of ['family','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
