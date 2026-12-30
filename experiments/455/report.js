const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Disagreement','Energy','Lower','Hindsight','None','Eight','Sixteen','Random'],S=['Motion 1','Python 1','Motion 2','Python 2','New rule','Forward','Linear','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
const pairs=[];for(let a=0;a<8;a++)for(let b=a+1;b<8;b++)pairs.push([a,b])
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Third','Last']);options('pair',pairs.map(([a,b])=>(a+1)+' and '+(b+1)))
function draw(){
 const r=R[+$('run').value],e=r.examples[3*+$('visit').value+(+$('sample').value)],k=+$('pair').value
 const max=Math.max(...e.errors)
 $('trace').innerHTML='<p>Error on 16 withheld queries for all 28 possible pairs. Shorter bars are better. Orange marks your selection.</p><div style="display:flex;gap:2px;background:#eee;align-items:end;height:96px">'+e.errors.map((a,j)=>'<span title="'+pairs[j].map(x=>x+1).join(' and ')+' · '+F(a)+'" style="flex:1;background:'+(k===j?'#b34920':'#176c61')+';height:'+100*a/max+'%"></span>').join('')+'</div>'+
 '<p>First withheld input with constant ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Method','Revealed readings','Forecast','Block error'],[...e.pred,e.pairs[k]].map((p,j)=>[j===7?'Your selection':K[j],j<3?e.orders[j].map(a=>a+1).join(' → '):j===3||j===7?pairs[j===3?e.best:k].map(a=>a+1).join(' and '):['None','All eight','All sixteen'][j-4],v(p),F(j===7?e.errors[k]:r.log[e.i][+$('sample').value][j])]))+
 '<details><summary>Inspect available inputs and answers after scoring</summary>'+table(['Number','Input with constant','Output'],e.inputs.map((p,j)=>[j+1,v(p),v(e.outputs[j])]))+'</details>'+
 '<details><summary>Ten proposal forecasts before observations</summary>'+table(['Source','Forecast'],e.options.map((s,j)=>[['Previous','History','Zero'][j]||('Upper '+(j-2)),v(s[0].map((_,l)=>e.x.reduce((a,b,k)=>a+b*s[k][l],0)))]))+'</details>'
}
for(const id of ['run','visit','sample','pair'])$(id).onchange=draw;draw()
$('scores').innerHTML=table(['Method','Motion','Python','Returning rules','Equal group average'],K.map((k,j)=>[k,...[0,1,2,3].map(i=>F(R.reduce((a,r)=>a+(i===3?r.avg:r.groups[i])[j],0)/R.length))]))
