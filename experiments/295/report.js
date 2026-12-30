const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['ring','stock','register','dial'],K=[0,1,2,4,8,'all']
options('world',W);options('item',R.map(r=>r.seed));options('budget',K);options('sample',[0,32,128,512,1024,2047])
$('item').value='9';$('budget').value='3';$('sample').value='4'
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],j=$('sample').value,e=r.examples[j],k=K[$('budget').value]
 $('demo').innerHTML='<p>Reading '+e.reading+' · button '+e.button+' · actual next reading '+e.actual+' · exact size '+r.dim+' numbers</p>'+table(['Memory','0','1','2','3'],['full','private'+k,'loop'+k].map(m=>[m,...r.models[m].pred[j].map((p,i)=>'<div style="border-bottom:5px solid '+(i===e.actual?'#087666':'#bdced7')+';background:linear-gradient(90deg,#b8e7df '+100*p+'%,transparent 0)">'+p.toFixed(4)+'</div>')]))
 $('stats').innerHTML=table(['Budget','Memory','Gap','Actual loss','Restarts','Passes'],K.flatMap(n=>['private','loop'].map(t=>{const a=R.map(v=>v[w].models[t+n]);return [n,t,...['gap','loss'].map(q=>(a.reduce((s,m)=>s+m[q],0)/20).toFixed(5)),a.reduce((s,m)=>s+m.miss,0),a.filter(m=>m.passed).length]})))
}
for(const id of ['world','item','budget','sample'])$(id).onchange=draw
draw()
