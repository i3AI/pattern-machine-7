const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=Object.keys(R[0].motion.models),f=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('channel',[1,2,3,4,5,6,7,8])
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],i=$('sample').value,c=$('channel').value,m=r.models.connected
 function plot(a,color){return '<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+a.map((v,j)=>(22+j*57)+','+(110-94*v)).join(' ')+'"/>'}
 $('demo').innerHTML='<p>Tick '+r.indices[i]+' · '+(r.age[i]?'hidden for '+r.age[i]+' ticks':'visible after prediction')+'. The eight channels run left to right. Black shows the measured signal, teal the combined forecast and orange the slower forecast.</p><svg role="img" aria-label="Actual and predicted readings" viewBox="0 0 448 222" style="width:100%;max-width:650px"><path d="M10 110H438" stroke="#a4b4c2"/><path d="M'+(22+57*c)+' 6v205" stroke="#aec4de" stroke-width="8"/>'+plot(m.slow[i],'#be612c')+plot(m.pred[i],'#008679')+plot(r.actual[i],'#152433')+'</svg><p>Channel '+(+c+1)+' · actual '+f(r.actual[i][c])+'. The slower unit received '+(100*m.weight[i][c]).toFixed(1)+'% weight in Connected.</p>'
 $('pairs').innerHTML=table(['Method','Fast estimate','Block forecast','Output','Actual'],K.map(k=>{let t=r.models[k];return [k,t.fast?f(t.fast[i][c]):'—',t.slow?f(t.slow[i][c]):'—',f(t.pred[i][c]),f(r.actual[i][c])]}))
 $('stats').innerHTML=table(['Method','Hidden','Early','Late','Visible','Block'],K.map(k=>[k,...['missing','early','late','visible','block'].map(a=>a in r.models[k]?f(R.reduce((s,t)=>s+t[w].models[k][a],0)/20):'—')]))
}
function reset(){const r=R[$('item').value][W[$('world').value]];options('sample',r.indices);$('sample').value='2';draw()}
$('world').onchange=reset;$('item').onchange=reset;$('sample').onchange=draw;$('channel').onchange=draw;reset()
