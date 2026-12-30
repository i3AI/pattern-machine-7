const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,W=['motion','sound','diffusion'],K=Object.keys(R[0].motion.models),f=x=>x.toFixed(4)
options('world',W);options('item',R.map(r=>r.seed));options('channel',[1,2,3,4,5,6,7,8])
function draw(){
 const w=W[$('world').value],r=R[$('item').value][w],e=r.examples[$('sample').value],c=$('channel').value
 function plot(v,col){return '<polyline points="'+v.map((x,j)=>(24+j*60)+','+(110-92*x)).join(' ')+'" stroke="'+col+'" stroke-width="3" fill="none"/>'}
 $('demo').innerHTML='<p>Gap tick '+e.age+' · channel '+(+c+1)+' · previous input '+f(e.before[c])+' · actual '+f(e.target[c])+'. Slow assigned '+(100*e.weight[0][c]).toFixed(1)+'% weight to memory.</p><svg role="img" aria-label="Measured and forecast values across eight channels" viewBox="0 0 472 220" style="width:100%;max-width:620px"><path d="M14 110H460" stroke="#a9bbcd"/><path d="M'+(24+60*c)+' 8v204" stroke="#dde7f2" stroke-width="10"/>'+plot(e.fast[0],'#ca7521')+plot(e.pred[0],'#058779')+plot(e.target,'#1d263b')+'</svg><p>Orange shows the internal fast forecast. Teal shows the combined prediction. Black shows the withheld measurement across all eight channels.</p>'
 $('pairs').innerHTML=table(['Method','Internal','Memory','Weight','Output','Actual'],K.map((k,i)=>[k,i<6?f(e.fast[i][c]):'—',i<5?f(e.context[i][c]):'—',i<5?f(e.weight[i][c]):'—',f(e.pred[i][c]),f(e.target[c])]))
 $('stats').innerHTML=table(['Method','Gap','Early','Late','Visible','Internal'],K.map(k=>[k,...['missing','early','late','visible','internal'].map(a=>r.models[k][a]===null?'—':f(R.reduce((s,t)=>s+t[w].models[k][a],0)/20))]))
}
function reset(){options('sample',R[$('item').value][W[$('world').value]].examples.map(e=>e.tick));draw()}
$('world').onchange=reset;$('item').onchange=reset;$('sample').onchange=draw;$('channel').onchange=draw;reset()
