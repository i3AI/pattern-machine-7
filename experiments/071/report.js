const $=id=>document.getElementById(id),rows=DATA.rows;
const names={first:'First level',long:'16 ticks',repeat:'Two levels',clock:'Every eighth',given:'Given timing',table:'Given table'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
function draw(){
 const data=rows.map(r=>r[$('world').value]),w=data[$('trial').value],i=$('item').value-1,r=w.examples[i];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const strip=(v,label)=>'<p>'+label+'</p><svg style="width:100%" viewBox="0 0 768 30">'+v.map((b,h)=>'<rect x="'+768*h/v.length+'" width="'+(768/v.length-1)+'" height="28" fill="'+(b?'#007973':'#dfe7e6')+'"><title>'+b+'</title></rect>').join('')+'</svg>';
 $('demo').innerHTML=strip(r.bits,'Last 128 ticks · teal means on')+strip(r.events,'Last eight outcomes for this learned ending')+strip(r.bursts,'Last eight burst lengths · teal means two ticks')+'<p>Tick '+r.t+' · '+(r.opportunity?'a burst can continue':'ordinary tick')+' · '+(r.active?'second level used':'first level used')+'. Actual next bit '+r.actual+'. True probability '+(r.target*100).toFixed(1)+'%.</p>'+table(['Forecast','Chance on'],Object.entries(names).map(([k,l])=>[l,(w.models[k].samples[i]*100).toFixed(2)+'%']))+'<p>Coverage of burst decisions in this run '+(w.recall*100).toFixed(1)+'%. First memory states '+w.firstStates+'.</p>';
 $('stats').innerHTML=table(['Method','Whole stream','Continuation'],Object.entries(names).map(([k,l])=>[l,...['error','distance'].map(f=>(data.reduce((s,t)=>s+t.models[k][f],0)/data.length).toFixed(6))]));
}
for(const k of ['trial','item','world'])$(k).onchange=draw;
draw();
