const $=id=>document.getElementById(id),names={next:'Next',held:'Withheld',joint:'Joint',direct:'Direct',recent:'Recent',suffix:'Eight'};
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
$('model').innerHTML=Object.entries(names).map(([k,l])=>'<option value="'+k+'">'+l+'</option>').join('');$('model').value='direct';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],a=d.x.slice(i,i+36),m=$('model').value;
$('demo').innerHTML='<svg viewBox="0 0 800 42" width="100%">'+a.slice(0,32).map((v,h)=>'<rect x="'+25*h+'" width="24" height="38" fill="'+((m==='suffix'?h>=24:d.models[m].lags.includes(31-h))?'#b8451d':'#245269')+'"/><text x="'+(25*h+12)+'" y="25" text-anchor="middle" fill="white">'+v+'</text>').join('')+'</svg><p>Tick '+(8192+i)+' · actual symbol four ticks later '+a[35]+'</p>'+table(['Method','Lags',...d.models.next.outputs[i].map((_,j)=>'Symbol '+j)],Object.entries(names).map(([id,l])=>[l,d.models[id].lags.join(', ')||'0–7',...d.models[id].outputs[i]]));
$('stats').innerHTML=table(['Method','Accuracy','Loss','Brier','Entries'],Object.entries(names).map(([id,l])=>[l,...['acc','loss','brier','entries'].map(f=>(r.reduce((s,v)=>s+v.models[id][f],0)/r.length).toFixed(f==='entries'?1:4))]));
}
for(let id of ['world','seed','model'])$(id).onchange=draw;
$('item').oninput=draw;draw();
