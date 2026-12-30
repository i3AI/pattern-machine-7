const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Grow','Static','Fixed','Single','Identity','Local'],P=Object.keys(R[0].compound)
options('item',R.map(r=>r.seed));options('path',[...P,...Object.keys(R[0].after)]);options('model',K.slice(0,5))
const F=x=>x.toFixed(5),cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+y.toFixed(2)+'</span>')
function draw(){
 const a=R[+$('item').value],m=+$('model').value,p=[...P,...Object.keys(a.after)][+$('path').value],e=a.examples[p],h=['Channel',1,2,3,4,5,6]
 $('demos').innerHTML=table(h,e.steps.flatMap((s,t)=>s.x.flatMap((x,j)=>[[p[t]+' input '+(j+1),...cells(x)],['Output',...cells(s.y[j])]])))
 $('pairs').innerHTML=table(h,[['New input',...cells(e.input)],...e.steps.flatMap((s,t)=>K.map((k,i)=>[k+' after '+p[t],...cells(s.pred[i])])),['Correct final',...cells(e.target)]])
 $('slots').innerHTML=table(['Rule',1,2,3,4,5,6,7,8],a.counts[m].map((x,i)=>['ABCD'[i],...x]))
 const avg=(k,keys,i)=>F(R.reduce((s,r)=>s+keys.reduce((u,l)=>u+r[k][l][i],0),0)/(R.length*keys.length))
 $('stats').innerHTML=table(['Model','A, B before','A, B after','C, D','Combined','Selected '+p],K.map((k,i)=>[k,avg('before',['A','B'],i),avg('after',['A','B'],i),avg('after',['C','D'],i),avg('compound',P,i),avg(p.length===1?'after':'compound',[p],i)]))
}
for(const id of ['item','path','model'])$(id).onchange=draw
draw()
