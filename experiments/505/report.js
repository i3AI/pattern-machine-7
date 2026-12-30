const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Model Predictive','Model Variance','Model Random','Model Full','Raw Predictive','Raw Variance','Raw Random','Raw Full','Constant'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>r.seed));options('scale',[48,768]);$('scale').value='1';options('sample',['First','Last','Largest excess error']);options('model',K);options('compare',K);$('compare').value='3'
function draw(){
 const [k,j,b,m,c]=['seed','scale','sample','model','compare'].map(id=>+$(id).value)
 const e=R[k].blocks[j].samples[b],matrix=a=>table([1,2,3,4,5,6,7,8],a.map(v=>v.map(F)))
 $('io').innerHTML='<p>Test '+(1+e.i)+' · returning readings '+V(e.x)+'<br>Actual next readings · '+V(e.y)+'</p>'+table(['Method','Predicted next readings','Error'],K.map((v,i)=>[v,V(e.out[i]),e.err[i].toFixed(4)]))
 $('detail').innerHTML=table(['Fast model','Forecast from returning readings','Weight before gap'],e.fast.map((v,i)=>[i+1,V(v),F(e.w[i])]))+'<p>Message · '+(V(e.inputs[m])||'None')+'</p><h4>Predicted table</h4>'+matrix(e.mat[m])+'<h4>Measured table</h4>'+matrix(e.target)
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','48 gaps · error','768 gaps · error','Savings at 48 (%)','Savings at 768 (%)'],K.map((v,i)=>[v,...S.cost.map(a=>'<meter min="0" max="2.7" value="'+a[i]+'"></meter> '+a[i].toFixed(4)),...[0,1].map(h=>c===i?'—':fmt(S.effects[h][c][i]))]))
}
for(const id of ['seed','scale','sample','model','compare'])$(id).onchange=draw
draw()
