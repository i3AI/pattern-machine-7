const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Across','Self','Variance','Random','Mean','Full','Constant'],F=x=>x.toFixed(2),V=x=>x.map(F).join(' ')
options('seed',R.map(r=>r.seed));options('size',[2,8]);$('size').value='1';options('sample',['First','Last','Largest loss']);options('question',['Shared','Private'])
function draw(){
 const [k,n,j,h]=['seed','size','sample','question'].map(id=>+$(id).value)
 const e=R[k].blocks[n].samples[j],v=a=>V(a.slice(4*h,4*h+4))
 $('io').innerHTML='<p>Step '+e.t+' · measured answer four steps later '+v(e.target)+'</p>'+table(['Source','Last arrival','Held readings'],e.x.map((a,i)=>[i+1,e.last[i],V(a)]))+table(['Method','Message','Forecast','Error'],K.map((a,i)=>[a,V(e.code[i])||'None',v(e.pred[i]),e.err[i][h].toFixed(4)]))
 const fmt=x=>F(x[0])+' ['+F(x[1])+', '+F(x[2])+']'
 $('graph').innerHTML=table(['Method','Two sources','Eight sources','Saving at selected size (%)'],K.map((a,i)=>[a,...S.cost.map(c=>'<meter min="0" max="1.3" value="'+c[i][h]+'"></meter> '+c[i][h].toFixed(4)),i?fmt(S.effects[n][0][i][h]):'—']))
}
for(const id of ['seed','size','sample','question'])$(id).onchange=draw
draw()
