const $=id=>document.getElementById(id),rows=DATA.rows;
const names={repeat:'Repeated',first:'Own',pool:'Pooled',prior:'Prior',ridge:'First groups ridge',raw:'Raw',rawRidge:'Raw ridge',sync:'Simultaneous',given:'Given'};
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('device',Array.from({length:12},(_,i)=>i+1));
function draw(){
 const data=rows.map(r=>r[$('world').value][$('size').value]),r=data[$('trial').value],i=+$('device').value,j=$('tick').value-1;
 const strip=(arr,label,raw)=>'<p>'+label+'</p><svg style="width:100%" viewBox="0 0 768 28">'+arr.map((v,h)=>'<rect x="'+h*16+'" y="2" width="14" height="24" stroke="'+(h==r.query[i]?'#f86a23':'none')+'" stroke-width="3" fill="'+(raw?(v>0?'#007973':'#ccd2d5'):'hsl('+(137*v+155)%360+',45%,42%)')+'"><title>Channel '+h+' · '+v+'</title></rect>').join('')+'</svg>';
 $('picture').innerHTML=strip(r.frames[j],'Earlier readings',true)+strip(r.frames[j+1],'Current readings',true)+strip(r.models.repeat.lower,'First groups')+strip(r.models.repeat.upper,'Second groups');
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('pairs').innerHTML='<p>Sensor '+r.query[i]+' · switch '+(i+1)+' '+(r.target[j][i]?'flipped':'stayed the same')+'</p>'+table(['Forecast','Chance of flip'],Object.entries(names).map(([k,l])=>[l,(100*r.models[k].samples[j][i]).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','All ticks','Flipped','Stayed'],Object.entries(names).map(([k,l])=>[l,...['error','on','off'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(5))]));
}
for(const k of ['trial','device','tick','size','world'])$(k).onchange=draw;
draw();
