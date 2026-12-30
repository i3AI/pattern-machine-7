const $=id=>document.getElementById(id),rows=DATA.rows;
const names={recent:'Recent events',lifetime:'Lifetime events',raw:'Recent adjacent',flat:'Flat eight',given:'Given trigger',fair:'Fair guess'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const bits=(n,k)=>n.toString(2).padStart(k,'0');
function draw(){
 const data=rows.map(r=>r[$('world').value]),w=data[$('trial').value],j=+$('phase').value,i=2*j+Number($('item').value),r=w.examples[i];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const strip=v=>'<svg style="width:100%" viewBox="0 0 768 48">'+v.map((b,h)=>'<rect x="'+(h%64)*12+'" y="'+24*Math.floor(h/64)+'" width="11" height="22" fill="'+(b?'#007973':'#dfe7e6')+'"><title>'+b+'</title></rect>').join('')+'</svg>';
 $('demo').innerHTML=strip(r.input)+'<p>Tick '+r.t+' · last eight '+bits(r.h,8)+' · reference trigger '+bits(r.trigger,4)+' · its three previous outcomes '+bits(r.history,3)+'.</p><p>Most weight went to '+(r.best==0?'the fair guess':r.best==1?'every tick':'ending '+bits(r.best,1).slice(1))+'. Reference trigger weight '+(100*r.weight).toFixed(2)+'%. True chance on '+(100*r.truth).toFixed(0)+'%. Actual bit '+r.actual+'.</p>'+table(['Method','Chance on'],Object.entries(names).map(([k,l])=>[l,(w.models[k].examples[i]*100).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','Early trigger','Late trigger','Whole stream'],Object.entries(names).map(([k,l])=>[l,...['early','late','all'].map(f=>(data.reduce((s,t)=>s+(f=='all'?t.models[k].all.error:t.models[k].phases[j][f].distance),0)/data.length).toFixed(6))]));
}
for(const k of ['trial','item','world','phase'])$(k).onchange=draw;
draw();
