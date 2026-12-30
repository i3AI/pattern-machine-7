const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,yn=x=>x?'Yes':'No',show=x=>x||'Empty',get=()=>R[+$('item').value][2+Number($('world').value)]
options('world',[2,3,4]);$('world').value='2';options('item',R.map(r=>r.seed));options('path',[1,2,3,4,5,6])
function draw(){
let n=2+Number($('world').value),r=get(),i=+$('path').value,M=Object.entries(r.models),m=r.models.witness,e=m.events[+$('revision').value]
$('demo').innerHTML='<p>Number of states after each revision</p><svg width="100%" viewBox="0 0 620 110">'+m.trace.map((v,j)=>'<rect x="'+(j*46+5)+'" y="'+(100-4*v)+'" width="38" height="'+(4*v)+'" fill="#54b797"/><text x="'+(j*46+13)+'" y="'+(91-4*v)+'">'+v+'</text>').join('')+'</svg>'+(e?'<p>On path '+e.path+' the learner predicted '+yn(e.pred)+' and observed '+yn(e.truth)+'. Histories '+show(e.x)+' and '+show(e.y)+' previously gave the same answers ('+e.before.join(', ')+'). Append '+e.suffix+' to both.</p>'+table(['History','After adding the ending','Observed arrival'],[e.x,e.y].map((x,j)=>[show(x),x+e.suffix,yn(e.after[j])])):'<p>No error prompted a revision.</p>')+'<p>New input · '+r.inputs[i].join('')+'. Actual arrival · '+yn(r.target[i])+'</p>'+table(['Method','Forecast','States','Questions','Shortest failure'],M.map(([k,v])=>[k,yn(v.pred[i]),v.states,v.deck.length,v.bad??'None']))+'<details><summary>Witness transition table</summary>'+table(['State','Representative','Tile 0','Tile 1','Tile 2','Output'],m.reps.map((x,j)=>[j,show(x),...m.B[j],yn(m.ends[j])]))+'</details>'
$('stats').innerHTML=table(['Method','Exact out of 20','Random errors','Median tests'],M.map(([k])=>{let a=R.map(v=>v[n].models[k]),c=a.map(x=>x.queries).sort((a,b)=>a-b);return [k,a.filter(x=>x.exact).length,(5*a.reduce((s,x)=>s+x.error,0)).toFixed(3)+'%',(c[9]+c[10])/2]}))
}
function reset(){let a=get().models.witness.events;options('revision',a.length?a.map((_,i)=>i+1):['None']);draw()}
$('world').onchange=$('item').onchange=reset;$('revision').onchange=$('path').onchange=draw;reset()
