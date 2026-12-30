const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const names={short:'Early',long:'Later',perfectShort:'Perfect early',perfectLong:'Perfect later',direct:'Direct'};
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value='225';
const positions=x=>Array.from({length:x.length/12},(_,k)=>{const v=x.slice(12*k,12*k+12);return v.indexOf(Math.max(...v))+1}).join(' → ');
function draw(){
 const j=get('step').value,r=rows.find(x=>x.seed==get('trial').value),i=2*(get('pair').value-1);
 let s='<table><tr><th>Input</th><th>No flash</th><th>Flash</th><th>Both</th><th>Error</th></tr>';
 for(const [k,label] of Object.entries(names)){
 const a=rows.map(x=>x.history[k][j]),m=avg(a.map(x=>x.paired[0]));
 s+='<tr><td>'+label+'</td>'+[0,1].map(t=>'<td>'+pc(avg(a.map(x=>x.acc[t][0])))+'</td>').join('')+'<td>'+pc(m)+'<div style="background:#006e6a;height:6px;width:'+pc(m)+'"></div></td><td>'+pc(avg(a.map(x=>(x.error[0][0]+x.error[1][0])/2)))+'</td></tr>';
 }
 get('scores').innerHTML=s+'</table>';
 const vector=(x,y,t)=>'<p>Input '+x.join('')+'</p><p>Output probabilities '+y.map(v=>v.toFixed(3)).join(' ')+'</p><p>Correct output '+t.join('')+'</p>';
 get('pairs').innerHTML='<div style="display:flex;flex-wrap:wrap;gap:16px">'+[i,i+1].map(u=>{
 const x=r.inputs.direct[u],out=r.lower.output[u],goal=positions(r.actual[u]);
 let p='<div style="flex:1;min-width:240px;overflow-wrap:anywhere"><h3>'+(u%2?'Flash':'No flash')+'</h3>Observed '+positions(x.filter((_,k)=>k%13!==12))+'<br>Actual tick 6 · '+goal+'<details><summary>First network, ticks 2–4<br>'+positions(out)+' (actual '+positions(r.ref[u])+')</summary>'+vector(x,out,r.ref[u])+'</details>';
 for(const [k,label] of Object.entries(names)){
 const a=r.inputs[k][u],y=r.history[k][j].output[u];
 p+='<details><summary>'+label+(k==='direct'?'':' ('+positions(a)+')')+' · predicted '+positions(y)+(positions(y)===goal?' ✓':' ✗')+'</summary>'+vector(a,y,r.actual[u])+'</details>';
 }
 return p+'</div>';
 }).join('')+'</div>';
}
for(const id of ['step','trial','pair'])get(id).onchange=draw;
draw();
