const $=id=>document.getElementById(id),rows=DATA.rows;
const names={repeat:'Repeated',corr:'Agreement',given:'Given switches',raw:'Individual sensors',ridge:'Direct ridge'};
for(const k of ['repeat','corr','given','raw'])names[k+'Full']=names[k]+' · all pairs';
const rules=['Off to on','On to off','Changed','Both on','Current on','Earlier on','Either on'];
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('device',Array.from({length:48},(_,i)=>i));
function draw(){
 const data=rows.map(r=>r[$('world').value]),r=data[$('trial').value],i=+$('device').value,j=$('tick').value-1;
 const strip=(arr,label,raw)=>'<p>'+label+'</p><svg style="width:100%" viewBox="0 0 768 28">'+arr.map((v,h)=>'<rect x="'+h*16+'" y="2" width="14" height="24" stroke="'+(h==i?'#f86a23':'none')+'" stroke-width="3" fill="'+(raw?(v>0?'#007973':'#ccd2d5'):'hsl('+(137*v+155)%360+',45%,42%)')+'"><title>Channel '+h+' · '+v+'</title></rect>').join('')+'</svg>';
 $('picture').innerHTML=strip(r.input[j],'Earlier sensor readings',true)+strip(r.input[j+1],'Current sensor readings',true)+strip(r.models.repeat.lower,'First predictive pass')+strip(r.models.corr.lower,'First pass using agreement')+strip(r.switch,'True switches')+strip(r.models.repeat.upper,'Second predictive pass')+strip(r.family,'True families');
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('pairs').innerHTML='<p>Target sensor '+i+' · next reading '+r.vote[j][i]+' · actual switch '+r.actual[j][i]+'. 1 means on.</p>'+table(['Forecast','Rule for grouping','Chance on'],Object.entries(names).map(([k,l])=>{const m=r.models[k];return [l,rules[m.bit-1]||'—',(100*m.samples[j][i]).toFixed(2)+'%']}));
 $('stats').innerHTML=table(['Method','Exact switches','Exact families','Physical error','Sensor error'],Object.entries(names).map(([k,l])=>[l,...['switches','families'].map(f=>k=='ridge'?'—':data.reduce((s,t)=>s+t.models[k][f],0)),...['error','noisy'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(5))]));
}
for(const k of ['trial','device','tick','world'])$(k).onchange=draw;
draw();
