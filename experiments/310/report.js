const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Aggregate','Mean','Match','Search'],F=x=>x.toFixed(3),letter=i=>'ABCDEFGHIJKLMNOP'[i],path=p=>p.map(letter).join('')
options('item',R.map(r=>r.seed));options('size',[4,16]);options('sample',['First','Worst Aggregate error'])
function draw(){
 const g=+$('size').value?'large':'small',e=R[+$('item').value][g].examples[+$('sample').value]
 $('demo').innerHTML=table(['Example','Input','Final output'],e.x.slice(0,4).map((x,i)=>[i+1,x.map(F).join(', '),e.y[i].map(F).join(', ')]))
 $('pairs').innerHTML=table(['Method','Order',1,2,3,4,5,6],[['New input','—',...e.x[4].map(F)],...K.map((k,i)=>[k,path(e.choices[i]),...e.pred[i].map(F)]),['Correct',path(e.path),...e.y[4].map(F)]])
 const names=e.slots.map(letter)
 $('grid').innerHTML=table(['First',...names,'Score'],[...e.dots.map((x,i)=>[names[i],...x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.75+')">'+y.toFixed(2)+'</span>'),F(e.left[i])]),['Score',...e.right.map(F),'']])
 const avg=(key,i)=>R.reduce((s,r)=>s+r[g][key][i],0)/R.length
 $('stats').innerHTML=table(['Method','Both correct','Mean squared error'],K.map((k,i)=>[k,(100*avg('accuracy',i)).toFixed(2)+'%',avg('error',i).toFixed(6)]))
}
for(const id of ['item','size','sample'])$(id).onchange=draw
draw()
