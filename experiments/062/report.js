const $=id=>document.getElementById(id),rows=DATA.rows;
const names={recent:'Recent',fixed:'Fixed',lifetime:'Lifetime',ridge:'Ridge',given:'Given',half:'50% guess'};
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));
function draw(){
 const data=rows.map(r=>r[$('world').value]),a=$('phase').value,r=data[$('trial').value].samples[4*a+Number($('device').value)];
 const missing=new Set(r.ids); const strip=(arr,label,raw)=>'<p>'+label+'</p><svg style="width:100%" viewBox="0 0 768 25">'+arr.map((v,j)=>'<rect x="'+j*16+'" width="15" height="24" fill="'+(raw?(missing.has(j)?'#d75328':v===0?'#97b3bd':v>0?'#007973':'#ccd2d5'):'hsl('+(137*v+155)%360+',45%,42%)')+'"><title>Channel '+j+' · '+(raw?(missing.has(j)?'missing':v):'group '+v)+'</title></rect>').join('')+'</svg>';
 $('picture').innerHTML=strip(r.input,'Current readings',true)+strip(r.recent,'Recent groups')+strip(r.fixed,'Fixed groups')+strip(r.given,'Actual wiring');
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('pairs').innerHTML=table(['Forecast',...r.ids.map(k=>'Sensor '+k)],[...Object.entries(names).map(([k,l])=>[l,...r.outputs[k].map(v=>(100*v).toFixed(1)+'%')]),['Actual',...r.actual.map(v=>v?'on':'off')]]);
 const avg=f=>(data.reduce((s,t)=>s+f(t),0)/data.length).toFixed(5);
 $('stats').innerHTML=table(['Method','Early','Late','Period','Entire stream'],Object.entries(names).map(([k,l])=>[l,...['early','late','all'].map(j=>avg(t=>t.phases[a][j][k])),avg(t=>t.all[k])]));
}
for(const k of ['trial','device','phase','world'])$(k).onchange=draw;
draw();
