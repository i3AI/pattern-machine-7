const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Predictive','Variance','Wide','Frozen','StaticPCA','StaticWide','Random','Mean','Last','Old','Full','Constant','Original'],F=x=>x.toFixed(3),head=['Channel',1,2,3,4,5,6,7,8]
options('run',R.map(r=>r.seed));options('lead',['Third reading','Average of 5–7']);options('visit',['Code','Motion']);options('window',['Full return','First 64'])
function draw(){
 const r=R[$('run').value],k=+$('sample').value,j=+$('lead').value
 $('trace').innerHTML='<details><summary>Eight input readings and messages to the readers</summary>'+table(head,r.hist[k].map((row,i)=>['Step '+(i+1),...row.map(F)]))+r.inputs.map((x,i)=>'<p><b>'+K[i]+'</b> '+x[k].map(F).join(', ')+'</p>').join('')+'</details>'+table(head,[...K.map((v,m)=>[v,...r.pred[k][j][m].map(F)]),['Independent target',...r.target[k][j].map(F)]])
}
$('sample').onchange=$('lead').onchange=draw
$('run').onchange=()=>{const r=R[$('run').value];options('sample',r.I.map(i=>(i<r.split+1024?'Code':'Motion')+' · '+(i+1)));draw()}
$('run').onchange()
$('visit').onchange=$('window').onchange=()=>{
 const a=K.map((v,k)=>[0,1].map(j=>R.reduce((s,r)=>s+r[+$('window').value?'early':'means'][$('visit').value][j][k],0)/R.length))
 $('scores').innerHTML=table(['Method','Third','Average 5–7','Both'],a.map(([x,y],k)=>[K[k],F(x),F(y),F((x+y)/2)+'<div style="height:7px;background:#136b66;width:'+Math.min(165,52*(x+y))+'px"></div>']))
}
$('visit').onchange()
