const $=id=>document.getElementById(id),rows=DATA.rows;
const names={posterior:'All consistent rules',first:'First',average:'Mean matrix',neural:'Recurrent network',isolated:'Isolated',lookup:'Script lookup'};
const colors=['Red','Blue','Green'],ink=['#b84531','#325caa','#147660'];
$('trial').innerHTML=rows.map((r,i)=>'<option value="'+i+'">'+r.seed+'</option>').join('');$('trial').value='0';
function draw(){
 const worlds=rows.map(r=>r[$('world').value]),w=worlds[$('trial').value],ck=w.checkpoints[$('size').value],t=ck.tests[$('length').value],j=$('item').value-1,i=+$('start').value;
 const table=(head,lines)=>'<div class="scroll"><table><tr>'+head.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+lines.map(a=>'<tr>'+a.map(k=>'<td>'+k+'</td>').join('')+'</tr>').join('')+'</table></div>';
 const seq=t.scripts[j];let c=i;
 const path=[i,...seq.map(a=>c=w.law[a][c])];
 $('demo').innerHTML='<p>'+ck.left+' rules still fit. Buttons in order</p><p style="overflow-wrap:anywhere">'+seq.map(v=>v?'B':'A').join(' ')+'</p><p>Actual hidden colors, revealed here for explanation. Only the endpoints are visible.</p><svg style="width:100%" viewBox="0 0 780 28">'+path.map((v,h)=>'<rect x="'+780*h/path.length+'" width="'+(780/path.length-1)+'" height="26" fill="'+ink[v]+'"><title>Step '+h+' · '+colors[v]+'</title></rect>').join('')+'</svg><p>Correct ending '+colors[t.actual[j][i]]+'</p>'+table(['Model',...colors],Object.entries(names).map(([k,l])=>[l,...t.models[k].examples[j][i].map(v=>(100*v).toFixed(1)+'%')]))+'<h3>Learned recurrent transitions</h3>'+table(['Button and start',...colors],ck.learned.flatMap((m,a)=>m.map((v,h)=>[(a?'B':'A')+' · '+colors[h],...v.map(x=>(x*100).toFixed(1)+'%')])));
 const data=worlds.map(r=>r.checkpoints[$('size').value].tests[$('length').value].models);
 $('stats').innerHTML=table(['Model','Correct probability','Error','Spread'],Object.entries(names).map(([k,l])=>[l,...['mass','error','spread'].map(f=>(data.reduce((s,t)=>s+t[k][f],0)/data.length).toFixed(4))]));
}
for(const k of ['trial','start','length','item','size','world'])$(k).onchange=draw;
draw();
