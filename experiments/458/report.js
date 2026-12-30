const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Effect','Raw','Variance','Mean','Clean','Clean Effect'],P=['']
for(let i=0;i<40;i++)for(let k=0;k<3;k++)P.push(P[i]+k)
const pct=x=>(100*x).toFixed(1)+'%',vec=x=>x.map(t=>t.toFixed(3)).join(', ')
options('run',R.map(r=>r.seed));options('method',K)
function draw(){
 const r=R[$('run').value],e=r.examples[$('trial').value],i=e.i,j=+$('method').value,z=r.methods[j],row=e.rows[j],a=r.start[i],d=r.goal[i]
 const strip=(x,b)=>'<svg viewBox="0 0 480 20" width="100%">'+x.map((v,k)=>'<rect x="'+(k*480/x.length)+'" width="'+(480/x.length-1)+'" height="18" fill="'+(b?(v?'#08695c':'#d9e5e6'):(v>0?'#126699':'#ad4821'))+'" opacity="'+(b?1:Math.min(1,.3+Math.abs(v)/4))+'"><title>'+String(v)+'</title></rect>').join('')+'</svg>'
 $('trace').innerHTML='<p>From '+a+' reach <b>'+d+'</b>. Room numbers are hidden from the learner. Blue and orange show positive and negative readings. Dark green marks yes answers.</p>'+table([K[j],'Measured values'],[['Start B',strip(row.x)],['Goal A',strip(row.y)],['Goal answers',strip(z.codes[0][0][d],true)],['Second phase at goal',strip(z.codes[0][1][d],true)],['Predicted endpoint answers',strip(z.chosen[i],true)]])+table(['Method','Presses','Actual room','World success'],K.map((k,m)=>[k,P[r.methods[m].ix[i]]||'Stay',r.methods[m].end[i],pct(r.score[m])]))+'<details><summary>Selected model readings rounded to three decimals</summary><p>B input '+vec(row.x)+'</p><p>A goal '+vec(row.y)+'</p><p>Predicted B endpoint '+vec(row.forecast)+'</p><p>Actual endpoint without sensor noise '+vec(row.truth)+'</p></details>'
}
$('run').onchange=()=>{const r=R[$('run').value];options('trial',r.examples.map(e=>e.i+' · Effect '+(r.methods[0].end[e.i]===r.goal[e.i]?'hit':'miss')));draw()}
$('method').onchange=$('trial').onchange=draw;$('run').onchange()
$('scores').innerHTML=table(['Method','Success','Answers changed','Stay choices'],K.map((k,j)=>[k,...['score','flips'].map(t=>(5*R.reduce((a,r)=>a+r.methods[j][t],0)).toFixed(2)+'%'),R.reduce((a,r)=>a+r.methods[j].ix.filter(x=>x===0).length,0)]))
