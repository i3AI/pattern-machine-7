const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Recursive','Flat','Mean','Pairs','Shuffle','Known','Truth'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed))
options('sample',['First','101','501','1501','Largest Recursive error'])
options('unit',Array.from({length:8},(_,i)=>(i<4?'Source ':'Receiver ')+(i%4+1)))
function draw(){
 const e=R[+$('item').value].examples[+$('sample').value],j=+$('unit').value,m=Math.max(...e.local.flat().map(Math.abs))
 $('demo').textContent='Group '+e.k+' · Command '+F(e.cmd)+' · Hidden dial '+F(e.theta)+' · Measured movement '+F(e.truth)
 $('chart').innerHTML='<svg viewBox="0 0 480 190" width="100%" role="img" aria-label="Eight local messages">'+e.local.map((v,i)=>v.map((x,k)=>'<rect x="'+60*i+'" y="'+(23*k+(k>=4?5:0))+'" width="58" height="21" fill="'+(x>0?'#206497':'#c86114')+'" opacity="'+(.1+.9*Math.abs(x)/m)+'"><title>'+F(x)+'</title></rect>').join('')).join('')+'</svg>'
 $('inputs').innerHTML=table(['Command','Prediction','Reading'],e.probes[j].map(a=>[vec(a.slice(0,4)),F(a[5]),F(a[4])]))+table(['Upper model','Input','Prediction','Target'],e.upper.map((a,i)=>[['Recursive','Flat','Shuffle','Known'][i],vec(a.x),vec(a.pred),vec(a.target)]))
 $('pairs').innerHTML=table(['Method','Prediction','Target','Squared error','Message'],K.map((k,i)=>[k,F(e.pred[i]),F(e.truth),F(e.loss[i]),vec(e.codes[i])]))
 $('stats').innerHTML=table(['Model','Average error'],K.map((k,i)=>[k,F(R.reduce((s,a)=>s+a.score[i],0)/R.length)]))
}
for(const id of ['item','unit','sample'])$(id).onchange=draw
draw()
