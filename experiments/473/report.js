const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Inferred','Fixed','Tick','Hold','Local','Flat','Told'],F=x=>x.toFixed(3)
options('run',R.map(r=>r.seed));options('count',['Zero','One','Two'])
let ids,ix
function draw(){
 const r=R[$('run').value],i=ids[$('origin').value],n=ix.indexOf(ix[i]+1)
 const strip=ix.slice(i-3,i+11).map((v,j)=>{const t=i+j-3;return '<div style="flex:1;text-align:center;padding:6px 0;background:'+['#c3e7df','#f6d6be','#d4e1f5'][v%3]+'">'+(t+1)+'<br>'+(t===i?'● now':'')+(t===n?'● next':'')+(t===i+6?'● +6':'')+'</div>'}).join('')
 $('trace').innerHTML='<div style="display:flex;font-size:12px">'+strip+'</div>'+table(['Reading',1,2,3,4,5,6,7,8],[['Current',...r.signal[i].map(F)],...K.map((v,k)=>[v,...r.pred[i][k].map(F)]),['Next state',...r.signal[n].map(F)],['Six ahead',...r.signal[i+6].map(F)]])
}
$('run').onchange=$('count').onchange=()=>{
 const r=R[$('run').value];ix=r.dur.flatMap((d,k)=>Array(d).fill(k))
 ids=ix.map((_,i)=>i).filter(i=>ix[i]>=4&&ix[i]<95&&ix[i+6]-ix[i]===+$('count').value)
 options('origin',ids.map(i=>i+1));draw()
}
$('origin').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Question',...K],['Six ahead','Next distinct'].map((v,i)=>[v,...K.map((_,k)=>F(R.reduce((a,r)=>a+r.means[i][k],0)/R.length))]))
