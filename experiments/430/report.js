const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const K=['Single','Whole','Budget','Pairs','Fast','Recent'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',DATA.rows.slice(0,20).map(r=>r.seed));options('view',['Separate','Mixed']);options('capacity',['33 slots · original','28 slots · additional']);options('sample',['First new combination','Second block','Third block','Later combination','First familiar return','Last block']);options('type',K.slice(0,4))
function draw(){
 const rows=(+$('capacity').value?DATA.matched:DATA.rows).filter(r=>r.mixed===Boolean(+$('view').value)),r=rows[+$('run').value],e=r.examples[+$('sample').value],l=r.log[e.t],k=+$('type').value,b=e.parts[k][+$('bank').value]
 $('trace').innerHTML='<p>Block '+e.t+' · hidden switches, green means on</p>'+[0,1,2,3].map(j=>'<span style="display:inline-block;margin:4px;padding:10px;background:'+((l[1]>>j)&1?'#006e6a':'#666')+';color:white">'+(j+1)+' '+((l[1]>>j)&1?'on':'off')+'</span>').join('')+
 '<p>First input including constant ['+v(e.x)+']. Pairs uses the original sensor coordinates internally. All final predictions below use the selected view.</p>'+
 table(['Method','Prediction','Measured response'],K.map((name,i)=>[name,v(e.pred[i]),v(e.target)]))+
 '<h4>'+K[k]+' · stored rules before update</h4>'+table(['Rule','Weight','Prediction','Target'],b.experts.map((p,i)=>[i+1,F(b.alpha[i]),v(p),v(b.target)]))+'<p>Combined bank forecast ['+v(b.prediction)+'].</p>'
 const avg=(i,key,j)=>rows.reduce((s,r)=>s+r[key][j][i],0)/rows.length
 $('scores').innerHTML='<p>Single passed '+rows.filter(r=>r.passes).length+' of 20 in this view and budget.</p>'+table(['Method','First','Next two','Rest','Whole','Late returns'],K.map((name,i)=>[name,...[0,1,2,3].map(j=>F(avg(i,'score',j))),F(avg(i,'ret',2))]))
}
function reset(){options('bank',Array.from({length:[8,1,1,4][+$('type').value]},(_,i)=>i+1));draw()}
for(const id of ['run','sample','view','capacity','bank'])$(id).onchange=draw
$('type').onchange=reset;reset()
