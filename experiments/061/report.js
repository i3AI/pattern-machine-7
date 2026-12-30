const $=id=>document.getElementById(id),rows=DATA.rows;
const names={current:'Simultaneous twice',low:'Simultaneous once',shuffle:'Shuffled time',repeat:'Repeat',direct:'Direct',given:'Given',pool:'Pool',ridge:'Ridge',detail:'Detail',half:'50% guess'};
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('device',Array.from({length:12},(_,i)=>i+1));
function draw(){
 const data=rows.map(r=>r[$('world').value][$('size').value]),r=data[$('trial').value],i=$('device').value;
 const missing=new Set(r.ids[i]); const strip=(arr,label,raw)=>'<p>'+label+'</p><svg style="width:100%" viewBox="0 0 768 25">'+arr.map((v,j)=>'<rect x="'+j*16+'" width="15" height="24" fill="'+(raw?(missing.has(j)?'#d75328':v===0?'#97b3bd':v>0?'#007973':'#ccd2d5'):'hsl('+(137*v+155)%360+',45%,42%)')+'"><title>Channel '+j+' · '+(raw?(missing.has(j)?'missing':v):'group '+v)+'</title></rect>').join('')+'</svg>';
 $('picture').innerHTML=strip(r.input[i],'Current readings',true)+strip(r.maps.direct,'One predictive pass')+strip(r.maps.repeat,'Two predictive passes');
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 $('pairs').innerHTML=table(['Forecast',...r.ids[i].map(k=>'Sensor '+k)],[...Object.entries(names).map(([k,l])=>[l,...r.models[k].samples[i].map(v=>(100*v).toFixed(1)+'%')]),['Actual',...r.target[i].map(v=>v?'on':'off')]]);
 $('stats').innerHTML=table(['Method','Mean','Lowest','Highest'],Object.entries(names).map(([k,l])=>{const x=data.map(s=>s.models[k].error);return [l,...[x.reduce((a,b)=>a+b)/x.length,Math.min(...x),Math.max(...x)].map(v=>v.toFixed(5))]}));
}
for(const k of ['trial','device','size','world'])$(k).onchange=draw;
draw();
