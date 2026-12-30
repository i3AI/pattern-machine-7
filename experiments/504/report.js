const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Address','Shuffled','Function','Raw','Full','Dense','Constant'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' '),names=['Original','New','Original returns','Pooled']
options('seed',R.map(r=>r.seed));options('phase',names.slice(0,3));options('sample',['First','Last','Largest loss vs Raw']);options('period',['Last 32','First eight'])
function draw(){
 const [k,j,b,p]=['seed','phase','sample','period'].map(id=>+$(id).value)
 const a=R[k].probes.filter(x=>x.phase===j),e=[a[0],a[a.length-1],a.reduce((x,y)=>x.cost[2]-x.cost[3]>y.cost[2]-y.cost[3]?x:y)][b],z=S[p]
 $('io').innerHTML='<p>Gap at '+e.t+' · first readings '+V(e.x)+'<br>Actual next readings · '+V(e.target)+'</p>'+table(['Method','Predicted next readings','Error'],K.map((v,i)=>[v,V(e.out[i]),e.cost[i].toFixed(4)]))
 $('io').innerHTML+=table(['Fast model','Prediction from the same first readings','Pre-gap weight'],DATA.fast[k][e.t].outputs.map((v,i)=>[i+1,V(v),F(e.msg[0][i]/8)]))
 $('mat').innerHTML=table(['Method','Message'],K.map((v,i)=>[v,V(e.msg[i])||'None']))+table([1,2,3,4,5,6,7,8],e.mat.map(a=>a.map(F)))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','Selected period error','Pooled error','Pooled Function savings (%)'],K.map((v,i)=>{const x=z.cost[3][i];return [v,z.cost[j][i].toFixed(4),'<meter min="0" max="3" value="'+x+'"></meter> '+x.toFixed(4),i===2?'—':fmt(z.effects[3][2][i])]}))
}
for(const id of ['seed','phase','sample','period'])$(id).onchange=draw
draw()
