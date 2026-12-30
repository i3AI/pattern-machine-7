const el=id=>document.getElementById(id);
const names={single:'Single outcome',global:'All carts',cue:'Matching carts'};
function bar(name,f,color){
 return '<div style="margin:14px 0"><div class="row"><span>'+name+'</span><b>'+(100*f).toFixed(2)+'%</b></div><div style="background:#e7eeea;height:12px"><div style="height:100%;background:'+color+';width:'+100*f+'%"></div></div></div>';
}
function demo(){
 const high=el('cue').selectedIndex,match=el('rule').selectedIndex;
 el('demo').innerHTML=[10,12,14,16].map((n,i)=>{
 const ok=Math.floor(i/2)===high;
 return bar('Position '+n+(ok?' · possible':' · impossible'),match?Number(ok)*.5:.25,ok?'#006e6a':'#b84425');
 }).join('');
 el('reason').textContent=match?'Each possible position gets half the probability.':'Half of the probability goes to positions this cart cannot reach.';
}
function chart(){
 const seed=el('seed').value;
 const [a,b]=[['masked','tv'],['masked','impossible'],['visible','tv'],['visible','accuracy']][el('metric').selectedIndex];
 el('chart').innerHTML=Object.entries(names).map(([id,label])=>{
 const rows=DATA.rows.filter(r=>r.condition===id&&(seed==='all'||r.seed===+seed));
 return bar(label,rows.reduce((s,r)=>s+r[a][b],0)/rows.length,id==='global'?'#b84425':'#006e6a');
 }).join('');
}
for(let i=20;i<30;i++)el('seed').innerHTML+='<option>'+i+'</option>';
el('cue').onchange=el('rule').onchange=demo;
el('seed').onchange=el('metric').onchange=chart;
demo();chart();
