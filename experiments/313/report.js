const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Loop','Cut','Stay','Marked','Global','Last'],F=x=>x.toFixed(3)
options('world',['Ring','Mixed']);options('item',R.map(r=>r.seed));options('visit',['First pair · 51','Second pair · 151','Return · 201','Final phase · 351']);options('tick',[1,2])
function draw(){
 const m=+$('world').value,A=R.map(r=>r[m?'mixed':'ring']),a=A[+$('item').value],e=a.examples[2*+$('visit').value+(+$('tick').value)]
 const L=m?['A','B','C','D']:['Right','Left','Stay in place','Reverse sign']
 $('demo').textContent='Tick '+e.tick+'. Rule in effect for this prediction was '+L[e.rule]+'. Prior active predictor was '+(e.previous+1)+'. Green shows positive values, orange negative.'
 const cells=x=>x.map(y=>'<span style="padding:3px;background:rgba('+(y<0?'223,134,55':'54,165,157')+','+Math.min(1,Math.abs(y))*.65+')">'+F(y)+'</span>')
 $('pairs').innerHTML=table(['Site',1,2,3,4,5,6],[['Input',...cells(e.x)],...K.map((k,i)=>[k,...cells(e.pred[i])]),['Actual',...cells(e.y)]])
 $('slots').innerHTML=table(['Rule',1,2,3,4,5,6,7,8],L.map((l,i)=>[l,...a.counts.map(c=>c[i])]))
 const vals=K.map((_,i)=>[0,1,2,3].map(t=>A.reduce((s,r)=>s+r.mse[t][i],0)/A.length)),max=Math.max(...vals.flat())
 $('stats').innerHTML=table(['Method','First pair','Second pair','Return','Final phase'],K.map((k,i)=>[k,...vals[i].map(x=>x.toFixed(5)+'<div style="height:6px;background:#20786d;width:'+100*x/max+'%"></div>')]))
}
for(const id of ['world','item','visit','tick'])$(id).onchange=draw
draw()
