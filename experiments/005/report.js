const el=id=>document.getElementById(id), outcomes=[10,12,14,16];
let historyList=[10,16,14,12,12],last=10;
function draw(){
 el('prior').textContent='Past results: '+historyList.join(', ')+'. Latest landing: '+last+'.';
 el('example').innerHTML='<table><tr><th>Training target</th>'+outcomes.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+['Latest outcome','Past frequencies'].map((label,i)=>'<tr><td>'+label+'</td>'+outcomes.map(x=>{
 const p=i?historyList.filter(v=>v===x).length/historyList.length:Number(last===x);
 return '<td style="background:rgba(0,110,106,'+p*.35+')">'+(p*100).toFixed(1)+'%</td>';
 }).join('')+'</tr>').join('')+'</table>';
}
for(const x of [...outcomes,'Reset']){
 const b=document.createElement('button');b.textContent=x;
 b.onclick=()=>{if(x==='Reset'){historyList=[10,16,14,12,12];last=10}else{historyList.push(last);last=x}draw()};
 el('buttons').append(b);
}
function chart(){
 const j=el('measure').selectedIndex;
 el('chart').innerHTML=Array.from({length:10},(_,i)=>{
 const pair=DATA.rows.filter(r=>r.seed===i+10);
 return '<div style="display:grid;grid-template-columns:54px 1fr;align-items:center;border-top:1px solid #ced6d1;padding:6px 0"><b>'+pair[0].seed+'</b><div>'+pair.map((r,k)=>{
 const v=r[j?'visible':'masked'][j===2?'accuracy':'tv']*100;
 return '<div style="display:grid;grid-template-columns:1fr 70px;align-items:center"><div style="background:#e7eeea"><div style="width:'+v+'%;height:9px;background:'+(k?'#b84425':'#006e6a')+'"></div></div><small style="text-align:right">'+v.toFixed(2)+'%</small></div>';
 }).join('')+'</div></div>';
 }).join('');
}
el('measure').onchange=chart;chart();draw();
