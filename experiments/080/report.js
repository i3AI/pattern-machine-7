const $=id=>document.getElementById(id),names={interval:'Changes',direct:'Direct ranking',repeat:'Reuse',full:'All pairs',single:'One memory'};
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const pct=v=>(100*v).toFixed(2)+'%';
$('seed').innerHTML=DATA.rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('seed').value='0';$('tick').value='65';
function draw(){
const w=$('world').value,rows=DATA.rows.map(r=>r[w]),d=rows[$('seed').value],e=d.examples[$('item').value],t=+$('tick').value;
const line=(a,y)=>'<polyline fill="none" stroke="#234955" stroke-width="2" points="'+a.map((v,i)=>(6+11*i)+','+(y-v*26)).join(' ')+'"/>';
$('demo').innerHTML='<p>A = '+d.A+' · B = '+d.B+' · C = '+d.C+' · Tick '+t+' · number '+e.x[t]+' · light '+e.v[t]+'</p><svg viewBox="0 0 726 100" style="width:100%">'+e.x.map((v,i)=>v===d.B||v===(w==='conflict'?d.C:d.A)?'<rect x="'+i*11+'" width="11" height="100" fill="'+(v===d.B?'#88bffe':'#b2ddbe')+'"/>':'').join('')+line(e.target1,36)+line(e.target2,88)+'<path stroke="#be4725" stroke-width="3" d="M'+(6+t*11)+' 0v100"/></svg>'+'<p>Votes for each possible copy signal</p>'+d.votes.map((v,i)=>'<span style="display:inline-block;margin:3px;padding:4px;background:'+(i===d.B?'#b0d8ff':'#e1eceb')+'">'+i+' → '+v+'</span>').join('')+table(['Question','Chosen numbers','Chance on','Answer'],[['First',d.first,pct(e.first[t]),e.target1[t]],...Object.entries(names).map(([k,l])=>[l,d.models[k].rule.join(' then ')||'Current',pct(e.pred[k][t]),e.target2[t]])]);
$('stats').innerHTML=table(['Model','Paired','Confidence','Ordinary accuracy','Loss'],Object.entries(names).map(([k,l])=>[l,...['paired','mass','ordinary','loss'].map(f=>{let v=rows.reduce((a,b)=>a+b.models[k][f],0)/rows.length;return f==='loss'?v.toFixed(3):pct(v)})]));
}
for(let id of ['world','seed','item'])$(id).onchange=draw;
$('tick').oninput=draw;draw();
