const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Independent','Split','Random','Original'],pct=x=>(100*x).toFixed(1)+'%',vec=x=>x.map(t=>t.toFixed(3)).join(', '),P=['']
for(let i=0;i<40;i++)for(let k=0;k<3;k++)P.push(P[i]+k)
options('run',R.map(r=>r.seed));options('method',K);options('task',['Route','One press','Four presses'])
const strip=x=>'<svg viewBox="0 0 480 22" width="100%">'+x.map((v,k)=>'<rect x="'+k*20+'" width="18" height="20" fill="#08695c" opacity="'+(.08+.92*Math.max(0,Math.min(1,v)))+'"><title>'+v+'</title></rect>').join('')+'</svg>'
function draw(){
 const r=R[$('run').value],m=r.methods[$('method').value],t=+$('task').value,o=m.out[t-1],e=(t?o.examples:m.routes)[$('trial').value],i=e.i
 const msg=t?'Start '+Math.floor(i/81)+', press '+e.actions.join(' → ')+'. Upper estimate '+o.pred[i]+', Lower estimate '+o.local[i]+', actual room <b>'+o.rooms[i]+'</b>.':'Start '+r.start[i]+', reach <b>'+r.goal[i]+'</b>. Press '+(P[m.ix[i]]||'nothing')+'. Actual endpoint '+m.end[i]+'.'
 const pairs=t?[['Initial B',e.code],['Upper forecast',e.output],['Lower forecast',e.lower],['Observed answers',e.target]]:[['Chosen endpoint',e.output],['Goal',e.target]]
 const more=t?[['B input',e.x],['Lower picture forecast',e.raw],['Observed picture',e.actual]]:[['B input',e.x],['A goal',e.y],['Forecast picture',e.forecast],['Actual endpoint without noise',e.truth]]
 $('trace').innerHTML='<p>'+msg+' Darker marks values nearer one. Colors clip to the range zero to one.</p>'+table(['Recorded','24 answers'],pairs.map(([k,x])=>[k,strip(x)]))+'<details><summary>Questions and values rounded to three decimals</summary>'+table(['Question','First press','Return test'],m.q.map(([p,h],k)=>[k+1,P[p]||'None',P[h+1]]))+pairs.concat(more).map(([k,x])=>'<p>'+k+' '+vec(x)+'</p>').join('')+'</details>'+table(['This world','Route','One','Four','Rank'],r.methods.map((z,j)=>[K[j],...z.scores.slice(0,3).map(pct),z.rank]))
}
$('run').onchange=$('method').onchange=$('task').onchange=()=>{const m=R[$('run').value].methods[$('method').value],t=+$('task').value;options('trial',(t?m.out[t-1].examples:m.routes).map(e=>e.i));draw()}
$('trial').onchange=draw;$('run').onchange()
const avg=(j,f)=>R.reduce((a,r)=>a+f(r.methods[j]),0)/R.length
$('scores').innerHTML=table(['Mean','Route','One','Four','Lower one','Lower four','Rank','Answer error one','Error four'],K.map((k,j)=>[k,...[0,1,2,3,4].map(i=>pct(avg(j,m=>m.scores[i]))),avg(j,m=>m.rank).toFixed(2),...[0,1].map(i=>avg(j,m=>m.out[i].err.reduce((a,b)=>a+b,0)/m.out[i].err.length).toFixed(5))]))
