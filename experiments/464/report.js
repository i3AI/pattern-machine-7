const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,A=['Transfer','Current','Persist','Lifetime','Snap','Products','Broken','Exact','Hindsight'],S=['A','B','Gain A','Gain B','Foreign'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('pair',Array.from({length:16},(_,i)=>i+1))
function draw(){
 const r=R[$('run').value].rows[$('visit').value],e=r.examples[$('sample').value],i=+$('pair').value
 const bars=x=>'<svg viewBox="0 0 400 70" width="100%">'+x.map((v,k)=>'<rect x="'+(k*55+4)+'" width="45" height="'+60*v/Math.max(...x)+'" y="'+(62-60*v/Math.max(...x))+'" fill="'+(k===r.idx[e.i]?'#b94f1b':'#126e67')+'"><title>'+k+' · '+F(v)+'</title></rect>').join('')+'</svg>'
 $('trace').innerHTML='<p>Measured errors for zero then rules 1–6. Orange is the choice from the two pairs. Shorter bars are better. Each row uses its own scale.</p>'+table(['Evidence','Proposals in order'],[['Two observed pairs',bars(e.errors)],['Expected error from true response',bars(e.risk)]])+'<p>Test input '+vec(e.q[i])+'</p>'+table(['Forecast',1,2,3,4,5,6,7,8],[...A.map((a,k)=>[a,...e.pred[k][i].map(F)]),['Observed',...e.target[i].map(F)]])+'<details><summary>Earlier device fit and training pairs</summary><p>Same test input before the change. Fitted output '+vec(e.before[i])+'</p><p>True old response without noise '+vec(e.old[i])+'</p>'+table(['When','Input','Observed'],[...e.u.map((x,j)=>['After',vec(x),vec(e.v[j])]),...e.x.map((x,j)=>['Before',vec(x),vec(e.y[j])])])+'</details>'
}
$('run').onchange=$('visit').onchange=()=>{const r=R[$('run').value].rows[$('visit').value];options('sample',r.examples.map(e=>e.i+' · '+(r.loss[e.i][0]>r.loss[e.i][1]?'hurt':r.loss[e.i][0]<r.loss[e.i][1]?'helped':'tie')));draw()}
$('sample').onchange=$('pair').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Method',...S],A.map((a,i)=>[a,...S.map((_,j)=>F(R.reduce((s,r)=>s+r.rows[j].avg[i],0)/R.length))]))
