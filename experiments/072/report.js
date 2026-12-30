const $=id=>document.getElementById(id),rows=DATA.rows;
const names={first:'First only',terminal:'Final endings',nodes:'All learned endings',search:'All short endings',terminalTable:'Final + table',nodesTable:'Learned + table',searchTable:'Short + table',given:'Given timing'};
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
const word=q=>q?(q[0]?q[1].toString(2).padStart(q[0],'0'):'Every tick'):'None';
function draw(){
 const data=rows.map(r=>r.runs[$('world').value]),w=data[$('trial').value],i=$('item').value-1,r=w.examples[i];
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const strip=v=>'<svg style="width:100%" viewBox="0 0 768 92">'+v.map((b,h)=>'<rect x="'+(h%64)*12+'" y="'+23*Math.floor(h/64)+'" width="11" height="21" fill="'+(b?'#007973':'#dfe7e6')+'"><title>'+b+'</title></rect>').join('')+'</svg>';
 $('demo').innerHTML=strip(r.input)+'<p>Tick '+r.tick+' · '+($('world').value==3?'no trigger effect':'true trigger '+word(w.key))+' · chance on '+(r.prob*100).toFixed(0)+'% · actual next bit '+r.actual+'.</p>'+table(['Method','Ending','Recent outcomes','Chance on'],Object.entries(names).map(([k,l])=>[l,word(w.models[k].choice),r.history[k].join('')||'—',(w.models[k].samples[i]*100).toFixed(2)+'%']));
 $('stats').innerHTML=table(['Method','Exact trigger','Coverage','Precision','Whole stream','Trigger error'],Object.entries(names).map(([k,l])=>[l,...['exact','recall','precision','error','distance'].map(f=>{const v=data.reduce((s,t)=>s+t.models[k][f],0);return f==='exact'?v:(v/data.length).toFixed(5)})]));
}
for(const k of ['trial','item','world'])$(k).onchange=draw;
draw();
