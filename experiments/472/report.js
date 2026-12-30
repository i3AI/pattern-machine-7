const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Learned','Exact','Shift','Naive','Local','Direct','Prior'],F=x=>x.toFixed(3),seq=n=>Array.from({length:n},(_,i)=>i+1),B=['Same change D','Unrelated change']
options('run',R.map(q=>q.seed));options('path',seq(12));options('tick',seq(16));$('tick').value='1'
function draw(){
 const r=R[$('run').value],k=+$('path').value,i=64+Number($('tick').value)
 $('trace').innerHTML=B.map((label,b)=>'<h4>'+label+'</h4>'+table(['Channel',...seq(8)],[['Previous input',...r.signal[k][b][i].map(F)],...K.map((v,j)=>[v,...r.pred[k][b][j][i].map(F)]),['Actual next',...r.signal[k][b][i+1].map(F)]])).join('')
}
$('run').onchange=$('path').onchange=$('tick').onchange=draw;draw()
$('plot').innerHTML=table(['World','Learned · D','Exact · D','Local · D','All checks'],R.map(r=>[r.seed,...[0,1,4].map((j,k)=>{let v=r.means[0][1][j];return F(v)+'<div style="height:7px;background:'+['#136b66','#48679d','#b25229'][k]+';width:'+Math.min(110,v*135)+'px"></div>'}),r.passed?'Pass':'Miss']))
$('scores').innerHTML=table(['Window',...K],B.flatMap((v,b)=>['First','2–8','9–16','All 80'].map((x,i)=>[v+' · '+x,...K.map((_,j)=>F(R.reduce((a,r)=>a+r.means[b][i][j],0)/R.length))])))
