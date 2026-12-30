const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Once','Frozen','Local','Direct','Copy','Exact','Aligned'],F=x=>x.toFixed(3), seq=n=>Array.from({length:n},(_,i)=>i+1)
options('run',R.map(r=>r.seed));options('view',['Fixed','Rewired']);options('event',seq(20).map(i=>i<=8?'New '+i:i<=12?'Unrelated '+(i-8):'Return '+(i-12)))
function draw(){
 const r=R[$('run').value],c=r.conditions[$('view').value],i=r.dur.slice(0,+$('event').value+1).reduce((a,b)=>a+b,0)+Number($('tick').value)
 $('trace').innerHTML=table(['At step '+(i+1),...seq(8)],[['Last input',...c.signal[i].map(F)],...K.map((k,j)=>[k,...c.pred[i][j].map(F)]),['Actual next',...c.signal[i+1].map(F)]])
}
$('tick').onchange=$('view').onchange=draw
$('run').onchange=$('event').onchange=()=>{options('tick',seq(R[$('run').value].dur[1+Number($('event').value)]));draw()}
$('event').value='12';$('view').value='1';$('run').onchange()
const avg=(b,k,i,j)=>R.reduce((a,r)=>a+r.conditions[b][k][i][j],0)/R.length
$('chart').innerHTML=table(['Return','Fixed Once','Rewired Once','Rewired Local'],seq(8).map(i=>[i,...[[0,0,'#136b66'],[1,0,'#b14e24'],[1,2,'#526579']].map(([b,j,color])=>{const v=avg(b,'early',i+11,j);return F(v)+'<div style="height:8px;background:'+color+';width:'+v*140+'px"></div>'})]))
$('scores').innerHTML=table(['Window',...K],['Fixed','Rewired'].flatMap((v,b)=>['Acquisition · early','Unrelated · early','Return · early','All after warmup','First reading per change','First return · early','First return · first reading'].map((x,i)=>[v+' · '+x,...K.map((_,j)=>F(avg(b,'means',i,j)))])))
