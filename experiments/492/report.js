const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Local','Fixed','Ideal','Direct','Window','Fresh','Zero','StateFree'],F=x=>x.toFixed(3),times=['Before swap','Mix · immediate','Mix · 64','Mix · 256','Mix · 2,047','Restored · immediate','Restored · 64','Restored · 1,024']
options('seed',R.map(r=>r.seed));options('time',times);$('time').value='3';options('sample',['First','Second','Third','Largest extra error vs Ideal']);options('ch',[1,2,3,4,5,6,7,8])
const cmd=a=>S.commands[a].map((v,i)=>v?(v>0?'+':'−')+(i+1):'').filter(Boolean).join(' ')
function draw(){
 const t=+$('time').value,j=+$('ch').value,r=R[$('seed').value].rows[t],e=r.samples[$('sample').value]
 $('io').innerHTML='<p>Situation '+e.i+' · current readings '+e.x.map(v=>v?F(v):'?').join(' / ')+'<br>Goal · '+e.goal.map(F).join(' / ')+'</p><p>Goal for channel '+(j+1)+' · '+F(e.goal[j])+' · generating command '+cmd(e.target)+'</p>'+table(['Learner','Motors','Forecast','Actual','Total error'],K.map((k,i)=>[k,cmd(e.chosen[i]),F(e.forecast[i][j]),F(e.actual[i][j]),F(e.error[i])]))
 $('diagram').innerHTML='<svg role="img" aria-label="Response by motor" viewBox="0 0 600 244"><path d="M300 0V240" stroke="currentColor"/>'+r.frame[j].map((v,i)=>'<text x="12" y="'+(21+30*i)+'" fill="currentColor">Motor '+(i+1)+'</text><rect x="'+(300+Math.min(0,v*195))+'" y="'+(5+30*i)+'" width="'+Math.abs(195*v)+'" height="18" fill="'+(v>=0?'#19766a':'#b8582f')+'"/><text x="516" y="'+(21+30*i)+'" fill="currentColor">'+F(v)+'</text>').join('')+'</svg>'
 $('graph').innerHTML=table(['Learner','Average gap closed %','Chosen world %','Local advantage [95% interval]'],K.map((k,i)=>{let v=S.mean[t][i],a=S.delta[t][i];return [k,F(v)+'<br><meter min="-10" max="100" value="'+v+'"></meter>',F(r.score[i]),i?F(a[0])+' ['+F(a[1])+', '+F(a[2])+']':'—']}))
}
for(const id of ['seed','time','sample','ch'])$(id).onchange=draw
draw()
