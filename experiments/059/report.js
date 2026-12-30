const $=id=>document.getElementById(id),rows=DATA.rows;
const names={raw:'Individual symbols',first:'First groups',second:'Second groups',pooled:'All together',1:'Direct 1 tick',4:'Direct 4 ticks',16:'Direct 16 ticks',64:'Direct 64 ticks',place:'Given places',region:'Given regions',repeat:'Repeated selection',flat:'Direct selection',repeatMix:'Repeated mixture',flatMix:'Direct mixture'};
function options(id,items){$(id).innerHTML=items.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('');$(id).value='0'}
options('trial',rows.map(r=>r.seed));options('query',Array.from({length:42},(_,i)=>(i<24?'Untested ':'Sampled ')+(i+1)));
function draw(){
 const a=$('task').value,t=rows[$('trial').value].tasks[a],i=$('lamp').value-1,j=+$('query').value;
 $('pairs').textContent='Observed '+t.keys[i].slice(0,6).map((s,k)=>s+' '+(t.target[i][k]?'on':'off')).join(', ')+'. Query symbol '+t.keys[i][6+j]+'. Actual lamp '+(t.target[i][6+j]?'on':'off')+'.';
 $('chart').innerHTML=Object.entries(names).map(([k,l])=>{const p=t.scores[k].examples[i][j];return '<div>'+l+(t.choices[k]?' ('+names[t.choices[k][i]]+')':'')+' <meter min="0" max="1" value="'+p+'"></meter> '+(100*p).toFixed(1)+'% on</div>'}).join('');
 const avg=(m,f)=> (rows.reduce((s,r)=>s+r.tasks[a].scores[m][f],0)/rows.length).toFixed(4);
 $('scores').innerHTML='<div class="scroll"><table><tr><th>Model</th><th>Untested places</th><th>Sampled places</th></tr>'+Object.entries(names).map(([k,l])=>'<tr><td>'+l+'</td><td>'+avg(k,'new')+'</td><td>'+avg(k,'seen')+'</td></tr>').join('')+'</table></div>';
}
for(const k of ['trial','query','lamp','task'])$(k).onchange=draw;
draw();
