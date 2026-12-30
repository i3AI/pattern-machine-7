const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Repeat','Forecast','Random','Pool','Informed','Short','Dense','Cut'],F=x=>x.toFixed(4),range=n=>Array.from({length:n},(_,i)=>i+1),head=['Channel',...range(8)]
options('run',R.map(r=>r.seed));options('sample',range(3));options('branch',['+ +','− +','+ −','− −']);options('lead',range(8));options('tick',range(4))
function draw(){
 const r=R[$('run').value],k=4*Number($('sample').value)+Number($('branch').value),j=+$('lead').value,t=8*Number($('tick').value)
 $('trace').innerHTML='<p>Delay '+(j+1)+' is affected by '+('AB'[r.kind[j]])+'. Repeat sends '+F(r.message[k][0][j])+'.</p>'+table(['Delay',...range(8)],[['True cause',...r.kind.map(i=>'AB'[i])],['Repeat group',...r.groups[0].map(i=>r.groups[0].indexOf(i)+1)]])+'<details><summary>Current inputs and earlier readings</summary>'+r.inputs.map((x,m)=>'<b>'+K[m]+'</b>'+x[k].map((a,i)=>'<p>'+(i===8?'Current':'Earlier '+(i+1))+' · '+a.map(F).join(', ')+'</p>').join('')).join('')+'</details>'+table(head,[...K.map((v,m)=>[v,...r.pred[k][m][j].slice(t,t+8).map(F)]),['Measured target',...r.target[k][j].slice(t,t+8).map(F)]])
}
for(const id of ['run','sample','branch','lead','tick'])$(id).onchange=draw
draw()
$('plot').innerHTML='<div style="height:160px;display:flex;align-items:end;gap:3px;position:relative;background:#edf4f3"><div style="height:2px;background:#b04d23;position:absolute;bottom:80%;width:100%"></div>'+R.map(r=>{const gain=100*(1-r.loss[0]/r.loss[7]);return '<div title="'+r.seed+' · '+gain.toFixed(2)+'%" style="flex:1;height:'+Math.max(1,gain*40)+'%;background:#136b66"></div>'}).join('')+'</div><p>One bar per world from 43200 through 43219. Hover to read the measured savings.</p>'
$('scores').innerHTML=table(['Method','Error','Relevant','Irrelevant'],K.map((v,k)=>[v,...[r=>r.loss[k],r=>r.ratio[0][k],r=>r.ratio[1][k]].map(f=>F(R.reduce((s,r)=>s+f(r),0)/R.length))]))
