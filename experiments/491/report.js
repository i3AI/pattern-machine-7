const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=DATA.stats,K=['Frame','Exact','Direct','Fresh','History','MeanEffect','Blind'],F=x=>x.toFixed(3),times=['Before swap','Swap · immediate','Swap · 64','Swap · 256','Swap · 2,047','Restored · immediate','Restored · 64','Restored · 1,024']
options('seed',R.map(r=>r.seed));options('time',times);$('time').value='2';options('sample',['First','Second','Third','Largest extra error vs Exact']);options('ch',[1,2,3,4,5,6,7,8])
const cmd=a=>S.commands[a].map((v,i)=>v?(v>0?'+':'−')+(i+1):'').filter(Boolean).join(' ')
function draw(){
 const t=+$('time').value,j=+$('ch').value,r=R[$('seed').value].rows[t],e=r.samples[$('sample').value]
 $('io').innerHTML='<p>Situation '+e.i+' · current readings '+e.x.map(v=>v?F(v):'?').join(' / ')+'<br>Earlier readings for History · '+e.old.map(v=>v?F(v):'?').join(' / ')+'<br>Goal · '+e.goal.map(F).join(' / ')+'</p><p>Goal for channel '+(j+1)+' · '+F(e.goal[j])+' · generating command '+cmd(e.target)+'</p>'+table(['Learner','Motors','Forecast','Actual','Total error'],K.map((k,i)=>[k,cmd(e.chosen[i]),F(e.forecast[i][j]),F(e.actual[i][j]),F(e.error[i])]))
 $('diagram').innerHTML='<svg viewBox="0 0 600 156" width="100%" role="img" aria-label="Measured sensor assignments">'+r.alignment.map((z,i)=>{let x=35+i*75,y=35+z*75;return '<line x1="'+x+'" y1="35" x2="'+y+'" y2="121" stroke="'+(r.layout[z]===i?'#198576':'#c65615')+'" stroke-width="3"/><text x="'+x+'" y="26" text-anchor="middle" fill="currentColor">'+(i+1)+'</text><text x="'+y+'" y="144" text-anchor="middle" fill="currentColor">'+(z+1)+'</text>'}).join('')+'</svg><p>Correctly matched · '+Math.round(8*r.correct)+' of 8</p>'
 $('graph').innerHTML=table(['Learner','Average gap closed %','Chosen world %','Frame advantage [95% interval]'],K.map((k,i)=>{let v=S.mean[t][i],a=S.delta[t][i];return [k,F(v)+'<br><meter min="-10" max="100" value="'+v+'"></meter>',F(r.score[i]),i?F(a[0])+' ['+F(a[1])+', '+F(a[2])+']':'—']}))
}
for(const id of ['seed','time','sample','ch'])$(id).onchange=draw
draw()
