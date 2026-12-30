const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Pair','Fast','Delay','Late','Flat','Current','Copy'],F=x=>x.toFixed(3)
options('run',R.map(r=>r.seed));options('sample',R[0].examples.map(e=>e.i+' · '+(e.i%4096<2048?'motion':'code')));options('order',['Original','Shuffled'])
function draw(){
 const e=R[$('run').value].examples[$('sample').value],o=+$('order').value,p=e.pred[o],x=e.current[o],t=e.trace[o]
 $('io').innerHTML='<p>Input after forecast · '+x.map((v,i)=>e.visible[i]?F(v):'?').join(' / ')+'</p>'+e.visible.map((v,i)=>v?'':'<h4>Channel '+(i+1)+' · target '+F(x[i])+'</h4><p>Slow '+F(t[0][i])+' · Pair fast component '+F(t[1][i])+' · slow weight '+F(t[2][i])+'</p>'+table(['Model','Before','After'],K.map((k,j)=>[k,F(p[0][j][i]),F(p[1][j][i])]))).join('')
 $('chart').innerHTML=table(['Model','Motion before','After','Code before','After'],K.map((k,j)=>[k,...[0,1,2,3].map(i=>{const v=R.reduce((a,r)=>a+r.life[o][i>>1][i%2][j],0)/R.length;return F(v)+'<br><meter min="0" max="1.7" value="'+v+'"></meter>'})]))
}
for(const id of ['run','sample','order'])$(id).onchange=draw
draw()
