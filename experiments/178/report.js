const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed));options('tick',DATA.rows[0].intervals.map((r,i)=>r.start+' · '+(i===0?'original':i<9?'changed':'restored')));options('item',[0,1,2]);options('h',[1,6])
const f=x=>x.toFixed(5),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].intervals[0].scores)
function draw(){
let r=DATA.rows[$('seed').value],s=r.intervals[$('tick').value],e=s.examples[$('item').value],h=+$('h').value
$('demo').innerHTML='<p>Goal · maximize channel 0. Previous button '+e.previous+' · stable readings '+e.x.slice(0,4).map(f).join(', ')+' · Gate uses '+(e.gate?'History':'Stored')+'. Each pair of bars shows the probability of one code, Anchor in purple and History in teal.</p><svg viewBox="0 0 560 120" width="100%">'+[e.static,e.post].map((a,b)=>a.map((v,i)=>'<rect x="'+(i+b*.5)*550/r.n+'" y="'+(115-110*v)+'" width="'+260/r.n+'" height="'+110*v+'" fill="'+(b?'#00776f':'#8350a1')+'"/>').join('')).join('')+'</svg>'+table(['Method','Value 0','Value 1','First press','True first-choice loss'],keys.map(k=>{let q=e.values[k][h],v=e.values.oracle[h],b=+(q[1]>q[0]);return [name(k),...q.map(f),b,f(Math.max(...v)-v[b])]}))+'<details><summary>All 96 input readings and learned signature counts</summary><p>'+e.x.map(f).join(' ')+'</p>'+table(['Code','Count for these signs','Anchor','History'],r.table.map((v,i)=>[i,v[e.sig],f(e.static[i]),f(e.post[i])]))+'</details>'
}
$('stats').innerHTML=table(['Method','Original','Early change','Late change','Return'],keys.map(k=>[name(k),...[0,1,8,9].map(i=>[0,1].map(h=>f(DATA.rows.reduce((s,r)=>s+r.intervals[i].scores[k][h],0)/20)).join(' / '))]))
$('tick').value='1';for(let id of ['seed','tick','item','h'])$(id).onchange=draw;draw()
