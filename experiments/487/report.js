const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,F=x=>x.toFixed(5),L=['Predictive','Sensory','Global','Search','Same','Surprise','Fixed','None','Sensory · own','Global · own','Search · own','Random','Hindsight']
options('seed',R.map(r=>r.seed));options('age',[2048,32768]);$('age').value='1';options('step',R[0].scores[0].samples.map(e=>e.i+(e.i%1024<512?' motion':' code')));options('channel',[1,2,3,4,5,6,7,8]);options('domain',['Motion','Code','Both equally'])
function draw(){
 const a=+$('age').value,d=+$('domain').value,j=+$('channel').value,r=R[$('seed').value].scores[a],e=r.samples[$('step').value],sgn=b=>b?'positive':'negative'
 $('io').innerHTML='<h4>Next sign on channel '+(j+1)+' · '+sgn(e.target[j])+'</h4>'+table(['Chooser','Sensor','Sign read','Shared reader','Own reader'],L.slice(0,8).map((k,i)=>{let b=i<7?e.actions[i][j]:null;return [k,b===null?'—':b+1,b===null?'—':sgn(e.current[b]),F(e.pred[i][j]),i===0?F(e.pred[0][j]):i<4?F(e.pred[i+7][j]):'—']}))
 $('input').innerHTML='<p>Earlier estimates · '+e.h.map(F).join(' / ')+'</p><p>Pair forecast · '+e.f.map(F).join(' / ')+'</p><p>Forecast group '+(e.groups[0]+1)+' · sensory group '+(e.groups[1]+1)+'</p>'
 $('plot').innerHTML=table(['Choice and reader','Average error','Question range'],L.map((name,i)=>{
 let v=Array.from({length:8},(_,c)=>R.reduce((s,w)=>{const rows=w.scores[a].loss.filter((_,k)=>d===2||k%2===d);return s+rows.reduce((u,k)=>u+k[i][c],0)/rows.length},0)/R.length),m=v.reduce((x,y)=>x+y,0)/8
 return [name,F(m)+'<br><meter min="0" max="0.32" value="'+m+'"></meter>',F(Math.min(...v))+' – '+F(Math.max(...v))]
 }))
}
for(const id of ['seed','age','step','channel','domain'])$(id).onchange=draw
draw()
