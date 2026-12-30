const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Moved A','Moved B','Moved C','Recent fit','Zero','Original A','Original B','Original C','Reuse','Local','Fixed','Selector'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', '),names=['A','B','C','Unfamiliar']
options('run',R.map(r=>r.seed));options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,e=r.examples[3*i+(+$('sample').value)],z=r.log.filter(a=>a[0]===i)
 $('trace').innerHTML='<p>Rule '+names[e.j]+'. The calibration omitted '+names[r.withheld]+'. Each column shows the average share of Reuse assigned during one block. Darker green means greater weight.</p>'+
 table(['Input',...z.map(a=>a[2]+1)],K.slice(0,5).map((k,j)=>[k,...z.map(a=>'<span style="padding:3px;background:rgba(27,140,107,'+a[27+j]+')">'+(100*a[27+j]).toFixed(0)+'%</span>')]))+
 '<p>Block '+(e.k+1)+' starts from ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Forecast','Predicted next reading'],[...e.pred,e.pred[e.j===3?9:e.j]].map((p,j)=>[K[j],v(p)]))+
 '<details><summary>Previous block’s fitted slopes</summary>'+table(['Input','Effect on outputs'],e.s.map((s,j)=>[j+1,v(s)]))+'</details>'
}
function reset(){options('visit',R[+$('run').value].examples.filter((a,i)=>i%3===0).map(e=>(e.i+1)+' · '+names[e.j]));draw()}
$('run').onchange=reset;$('visit').onchange=$('sample').onchange=draw;reset()
$('scores').innerHTML=table(['Model','Familiar · blocks 2–3','Unfamiliar · last four'],[8,9,10,11].map(j=>[K[j],...['early','late'].map(key=>F(R.reduce((s,r)=>s+r[key][j],0)/R.length))]))
