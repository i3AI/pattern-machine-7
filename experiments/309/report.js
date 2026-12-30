const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Joint','Parts','Restricted','Search','Local'],F=x=>x.toFixed(3),path=p=>p.map(i=>'ABCD'[i]).join('')
options('item',R.map(r=>r.seed));options('sample',['Across · first','Across · worst Joint','Across · worst Parts','Within · first','Within · worst Joint','Within · worst Parts']);options('group',['Across families','Within a family'])
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],g=+$('group').value?'within':'cross'
 $('demo').innerHTML=table(['Example','Input','Final output'],e.x.slice(0,4).map((x,i)=>[i+1,x.map(F).join(', '),e.y[i].map(F).join(', ')]))
 $('pairs').innerHTML=table(['Method','Order',1,2,3,4,5,6],[['New input','—',...e.x[4].map(F)],...K.map((k,i)=>[k,i<4?path(e.choices[i]):'—',...e.pred[i].map(F)]),['Correct',path(e.path),...e.y[4].map(F)]])
 const avg=(key,i)=>R.reduce((s,r)=>s+r[g][key][i],0)/R.length
 $('stats').innerHTML=table(['Method','Both correct','Mean squared error'],K.map((k,i)=>[k,i<4?(100*avg('accuracy',i)).toFixed(2)+'%<div style="height:7px;background:#20786d;width:'+100*avg('accuracy',i)+'%"></div>':'—',avg('error',i).toFixed(6)]))
}
for(const id of ['item','sample','group'])$(id).onchange=draw
draw()
