const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Direct','Roll','Immediate','Known','NoPush'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),avg=f=>R.reduce((s,a)=>s+f(a),0)/R.length,move=k=>k?(k-1)*45+'°':'Coast'
options('item',R.map(r=>r.seed));options('sample',['First','Highest Direct regret','Largest gain over Immediate','Largest gain over Roll']);options('method',K.slice(0,4));options('move',Array.from({length:9},(_,i)=>move(i)))
function draw(){
 const j=+$('method').value,e=R[+$('item').value].examples[+$('sample').value],k=+$('move').value,t=j===2?e.near:e.land,p=e.pred[j]
 const scale=130/Math.max(1,...[...t,...p,e.goal].flat().map(Math.abs)),X=v=>160+scale*v[0],Y=v=>150-scale*v[1]
 const circle=(v,r,c)=>'<circle cx="'+X(v)+'" cy="'+Y(v)+'" r="'+r+'" fill="'+c+'"/>'
 $('plot').innerHTML='<svg viewBox="0 0 320 300" style="width:100%;max-width:400px;background:#f4f7f8" aria-label="Predictions and outcomes for nine launches">'+circle(e.goal,.5*scale,'#ffd5b3')+circle(e.goal,3,'#b34312')+t.map((v,i)=>'<line x1="'+X(v)+'" y1="'+Y(v)+'" x2="'+X(p[i])+'" y2="'+Y(p[i])+'" stroke="#80919c"/>'+circle(v,i===k?7:4,'#08735b')+circle(p[i],i===k?5:3,'#28428e')).join('')+'</svg>'
 $('demo').textContent='Orange target area, blue forecasts and green '+(j===2?'noise-free next positions':'simulated landings')+'. Larger dots mark '+move(k)+'. Flight '+(e.i+1)+', target ['+vec(e.goal)+'].'
 $('pairs').innerHTML=table(['Method','Chosen launch','Actual landing','Squared distance','Regret'],K.map((m,i)=>[m,move(e.choice[i]),vec(e.land[e.choice[i]]),F(e.loss[i]),F(e.regret[i])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Earlier reading',vec(e.history[0])],['Current reading',vec(e.history[1])],['True start for Known',vec(e.x)],['Velocity for Known',vec(e.v)]])+table(['Launch','Forecast','Comparison target'],p.map((v,i)=>[move(i),vec(v),vec(t[i])]))
 $('stats').innerHTML=table(['Method','Landing error','Regret','Hits'],K.map((m,i)=>[m,F(avg(r=>r.score[i][0])),F(avg(r=>r.score[i][1])),(100*avg(r=>r.score[i][2])).toFixed(1)+'%']))
}
for(const id of ['item','sample','method','move'])$(id).onchange=draw
draw()
