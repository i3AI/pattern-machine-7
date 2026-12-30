const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Merge','Least','Frozen','Open','Marked'],F=x=>x.toFixed(4),L=['Left','Right','Keep','Negate','Negative left','Negative right'],V=['First','Onset','New','Return','Mixed']
options('item',R.map(r=>r.seed));options('visit',V);options('site',Array.from({length:48},(_,i)=>i+1));options('model',K.slice(0,4));options('window',['After tick four','First four ticks','All ticks'])
function draw(){
 const r=R[+$('item').value],e=r.examples[+$('visit').value],j=+$('site').value,m=+$('model').value
 $('demo').textContent='Tick '+e.tick+'. Actual rule '+L[e.rule[j]]+'. Left, center and right inputs were '+[e.x[(j+47)%48],e.x[j],e.x[(j+1)%48]].map(F).join(', ')+'.'
 $('pairs').innerHTML=table(['Method','Prediction','Actual'],K.map((k,i)=>[k,F(e.pred[i][j]),F(e.target[j])]))
 $('grid').innerHTML='<p>Each cell shows the distance to the closest stored rule at the end of that phase. Green marks a distance of 0.2 or less.</p>'+table([K[m],'Slots',...L],r.states.map((s,t)=>[['First','New','Return','Mixed'][t],s.weights[m].length,...s.dist[m].map(x=>'<span style="background:'+(x<=.2?'#c5eae0':'#fbe1ca')+';padding:3px;color:#18302f">'+F(x)+'</span>')]))
 const b=r.log[0][0]
 $('merge').innerHTML=b?'<h3>First merge at tick '+b.tick+'</h3><p>Each row shows the three weights used to predict the center reading. Only the merged rule survives.</p>'+table(['Predictor','Left','Center','Right'],[['Slot '+(b.keep+1),...b.old[0].map(F)],['Slot '+(b.free+1),...b.old[1].map(F)],['Combined',...b.joint.map(F)]]):'No merge required.'
 const w=['late','early','full'][+$('window').value]
 $('stats').innerHTML=table(['Method',...V],K.map((k,i)=>[k,...Object.keys(r.windows).map(b=>(R.reduce((sum,v)=>sum+v.windows[b][w][i],0)/R.length).toFixed(5))]))
}
for(const id of ['item','visit','site','model','window'])$(id).onchange=draw
draw()
