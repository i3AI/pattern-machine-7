const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Group','Peer','Separate','Memory','Forward','Hard','Reference']
options('item',R.map(r=>r.seed));options('coverage',[3,5]);options('length',[2,8]);options('filter',['Unfamiliar crossing','Unrestricted']);options('sample',['First','Largest Group error','Largest gain over Separate'])
function draw(){
 const k=[3,5][+$('coverage').value],l=[2,8][+$('length').value],prefix=+$('filter').value?'all':'',d=R[+$('item').value][k],e=d[prefix+l].examples[+$('sample').value]
 $('demo').textContent='Signs '+e.signs.join(' → ')+'. Possible starts '+e.left.join(', ')+'. Possible finishes '+e.right.join(', ')+'. Halfway in '+e.ask.join(', ')+'? '+(e.answer?'Yes':'No')+'. Actual route (hidden during inference) '+e.path.join(' → ')+'. The darker the cell, the more likely the lane.'
 const pct=x=>(100*x).toFixed(1)+'%'
 $('pairs').innerHTML=table(['Model',0,1,2,3,4,5,'Yes'],[...K.map((m,i)=>[m,...e.belief[i].map(x=>'<span style="background:rgba(42,152,145,'+(.7*x)+');padding:3px">'+pct(x)+'</span>'),pct(e.p[i])]),['Truth',...[0,1,2,3,4,5].map(j=>j===e.path[l/2]?'Here':'—'),pct(e.answer)]])
 $('training').innerHTML=table(['Sign','Group',...Array.from({length:6},(_,i)=>'From '+i)],d.rows.map((row,i)=>[i,d.groups[i],...row.map(x=>x<0?'?':x)]))
 $('stats').innerHTML=table(['Method','3 seen · 2 steps','3 seen · 8 steps','5 seen · 2 steps','5 seen · 8 steps'],K.map((m,i)=>[m,...[3,5].flatMap(c=>[2,8].map(n=>(R.reduce((s,r)=>s+r[c][prefix+n].error[i],0)/R.length).toFixed(4)))]))
}
for(const id of ['item','coverage','length','filter','sample'])$(id).onchange=draw
draw()
