const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Error','Raw','Change','Random','Domain','Global','Recent'],F=x=>x.toFixed(3),head=['Channel',1,2,3,4,5,6,7,8],colors=['#136b66','#bc5524','#5866a5','#876522']
options('run',R.map(r=>r.seed));options('lead',['Future mean','Mean absolute change']);options('visit',['Code','Motion']);options('window',['All eligible','First four'])
function draw(){
 const r=R[$('run').value],k=+$('sample').value,j=+$('lead').value
 $('trace').innerHTML='<p>Measured assignments through both visits. Colors identify groups within a row. White separates code from motion. The black underline marks the selected window.</p>'+K.slice(0,3).map((v,m)=>'<b>'+v+' · group '+(1+r.states[k][m])+'</b><div style="display:flex;height:24px;margin:5px 0 10px">'+r.states.map((a,i)=>'<span title="Reading '+(r.I[i]+1)+' · group '+(a[m]+1)+'" style="flex:1;background:'+colors[a[m]]+';margin-left:'+(i&&r.domain[i]!==r.domain[i-1]?8:0)+'px;border-bottom:'+(k===i?'7px solid #101622':'none')+'"></span>').join('')+'</div>').join('')+'<details><summary>Actual summaries entering the grouping models</summary>'+K.slice(0,3).map((v,m)=>'<p>'+v+' '+r.feature[k][m].map(F).join(', ')+'</p>').join('')+'</details>'+table(head,[...K.map((v,m)=>[v,...r.pred[k][m][j].map(F)]),['Independent target',...r.target[k][j].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{const r=R[$('run').value];options('sample',r.I.map((i,k)=>(r.domain[k]?'Motion':'Code')+' · '+(i+1)));draw()}
$('run').onchange()
$('visit').onchange=$('window').onchange=()=>{
 $('scores').innerHTML=table(['Method','Future mean','Mean absolute change'],K.map((v,k)=>[v,...[0,1].map(j=>F(R.reduce((s,r)=>s+r[+$('window').value?'early':'means'][$('visit').value][k][j],0)/R.length))]))
}
$('visit').onchange()
