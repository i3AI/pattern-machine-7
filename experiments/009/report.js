const el=id=>document.getElementById(id),pct=n=>(n*100).toFixed(2)+'%';
const labels=['One light','Count pairs','Add lights','Add products','Neural network'];
const keys=['single','pair','linear','products','network'];
const opts=xs=>xs.map(x=>'<option>'+x+'</option>').join('');
el('run').innerHTML=opts([...new Set(DATA.rows.map(r=>r.seed))]);
el('pattern').innerHTML=opts(DATA.rows[0].examples.slice(0,32).map(x=>x.pattern));
let states=[true,false];
function rule(){
 for(const [i,id] of ['left','right'].entries()){
  el(id).setAttribute('aria-pressed',String(states[i]));
  el(id).textContent=(i?'Second':'First')+' light '+(states[i]?'on':'off');
 }
 el('rule').textContent=states[0]===states[1]?'Same → short movement. One or two spaces.':'Different → long movement. Three or four spaces.';
}
function draw(){
 const r=DATA.rows.find(x=>x.seed===+el('run').value&&x.task===el('task').value);
 const q=el('q').selectedIndex, ex=r.examples.find(x=>x.query===q&&x.pattern===el('pattern').value);
 const ids=r.assignment[q].slice(0,r.task==='single'?1:2);
 el('lights').innerHTML=[...ex.pattern].map((x,i)=>'<div style="flex:1;padding:10px;text-align:center;border:3px solid '+(ids.includes(i)?'#b84425':'#d5dedb')+';background:'+(x==='1'?'#122e38;color:white':'#e7eeea')+'">'+(i+1)+'<br>'+(x==='1'?'ON':'OFF')+'</div>').join('');
 el('answer').textContent='Relevant light'+(ids.length===1?' ':'s ')+ids.map(i=>i+1).join(' and ')+'. Correct range: '+(ex.truth[0]?'short.':'long.');
 el('forecasts').innerHTML='<table><tr><th>System</th><th>1 space</th><th>2 spaces</th><th>3 spaces</th><th>4 spaces</th></tr>'+[ex.truth,...ex.p].map((p,i)=>'<tr><td>'+(i?labels[i-1]:'Correct odds')+'</td>'+p.map(v=>'<td>'+pct(v)+'</td>').join('')+'</tr>').join('')+'</table>';
 const avg=(t,k)=>DATA.rows.filter(x=>x.task===t).reduce((s,x)=>s+x.history[+el('step').value][k],0)/20;
 el('compare').innerHTML='<table><tr><th>Model</th><th>One light matters</th><th>Comparison matters</th></tr>'+keys.map((k,i)=>'<tr><td>'+labels[i]+'</td><td>'+pct(avg('single',k))+'</td><td>'+pct(avg('relationship',k))+'</td></tr>').join('')+'</table>';
}
for(const [i,id] of ['left','right'].entries())el(id).onclick=()=>{states[i]=!states[i];rule()};
for(const id of ['run','task','q','pattern','step'])el(id).onchange=draw;
rule();draw();
