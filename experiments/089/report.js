const $=id=>document.getElementById(id),names={repeat:'Repeated',one:'One message',long:'Direct fifteen',short:'Direct eight',now:'Current only'};
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('item').value='0';
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
function draw(){
const i=+$('item').value,r=DATA.rows.map(z=>z[$('world').value]),d=r[$('seed').value],a=d.x.slice(i,i+19),p=d.lower[i+14],t=d.messages[i+14],k=p.length;
$('demo').innerHTML='<svg viewBox="0 0 760 46" width="100%">'+a.map((v,h)=>'<rect x="'+40*h+'" width="38" height="42" fill="'+(h<15?'#245269':h===18?'#b8451d':'#737e81')+'"/><text x="'+(40*h+19)+'" y="27" text-anchor="middle" fill="white">'+v+'</text>').join('')+'</svg><p>Tick '+(8192+i)+' · top two '+Math.floor(t/(4*k))+' then '+Math.floor(t/4)%k+' · confidence range starts at '+25*(t%4)+'%</p>'+table(['Forecast','Actual',...p.map((_,j)=>'Symbol '+j)],[['Next tick',a[15],...p],...Object.entries(names).map(([id,l])=>[l,a[18],...d.models[id].outputs[i]])]);
$('stats').innerHTML=table(['Method','Accuracy','Loss','Brier','Entries'],Object.entries(names).map(([id,l])=>[l,...['acc','loss','brier','entries'].map(f=>(r.reduce((s,v)=>s+v.models[id][f],0)/r.length).toFixed(f==='entries'?1:4))]));
}
for(let id of ['world','seed'])$(id).onchange=draw;
$('item').oninput=draw;draw();
