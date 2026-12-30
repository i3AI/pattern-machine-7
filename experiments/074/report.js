const $=id=>document.getElementById(id),rows=DATA.rows;
const names={scratch:'Fresh search',transfer:'Transfer',frozen:'Frozen',given:'Given',raw:'Raw',legacy:'Old forecast',fair:'Fair'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const bits=(n,k)=>n.toString(2).padStart(k,'0'),word=n=>n.toString(2).slice(1);
function draw(){
 const data=rows.map(r=>r[$('world').value]),w=data[$('trial').value],i=+$('item').value,r=w.examples[i],source=rows[$('trial').value];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const strip=v=>'<svg style="width:100%" viewBox="0 0 768 48">'+v.map((b,h)=>'<rect x="'+(h%64)*12+'" y="'+24*Math.floor(h/64)+'" width="11" height="22" fill="'+(b?'#007973':'#dfe7e6')+'"><title>'+b+'</title></rect>').join('')+'</svg>';
 $('demo').innerHTML='<p>Last 128 ticks · teal means on</p>'+strip(r.input)+'<p>Source pattern '+word(source.pick)+' · prior outcomes '+bits(r.chosen,3)+'. Actual target pattern '+word(w.target)+' · prior outcomes '+bits(r.history,3)+'. Previous lamp answers '+(r.labels.join(' ')||'none')+'.</p><p>True chance on '+(r.truth*100).toFixed(0)+'% · observed lamp '+r.actual+'</p>'+table(['Method','Chance on'],Object.entries(names).map(([k,l])=>[l,(w.models[k].samples[i]*100).toFixed(2)+'%']))+'<details><summary>Learned source forecasts</summary>'+table(['Three outcomes','Chance of on at next event'],source.forecast.map((p,h)=>[bits(h,3),(100*p).toFixed(2)+'%']))+'</details>';
 $('stats').innerHTML=table(['Method','2–8','9–32','97–128','All'],Object.entries(names).map(([k,l])=>[l,...['early','middle','late','all'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(5))]));
}
for(const k of ['trial','item','world'])$(k).onchange=draw;
draw();
