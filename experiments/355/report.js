const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Choose','Known','Fixed','Mean','Direct'],F=x=>x.toFixed(5),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('step',[16,17,20,32,33,36,48]);options('sample',['First','Worst Choose error']);$('step').value='1'
function draw(){
 const i=+$('step').value,r=R[+$('item').value],e=r.examples[2*i+(+$('sample').value)],l=r.log[e.t]
 $('strip').innerHTML=r.log.map((a,t)=>'<span title="Block '+(t+1)+'" style="display:inline-block;text-align:center;width:22px;margin:1px;color:white;background:'+(a.true===a.chosen?'#126959':'#ae4717')+'">'+(a.chosen+1)+'</span>').join('')
 $('demo').textContent='Connected source '+(l.true+1)+', chosen source '+(l.chosen+1)+'. Forces ['+vec(e.force)+']. Remote target ['+vec(e.truth)+'].'
 $('pairs').innerHTML=table(['Method','Forecast','Remote meter','Squared distance'],K.map((k,h)=>[k,vec(e.pred[h]),vec(e.truth),F(e.loss[h])]))
 $('inputs').innerHTML=table(['Source','Readings','Local forecast','Local meter','Remote forecast'],e.actions.map((a,h)=>[h+1,vec(e.x[h]),vec(a),vec(e.local[h]),vec(e.candidates[h])]).concat([['Receiver',vec(e.x[3]),'—','—',vec(e.pred[0])]]))
 $('stats').innerHTML=table(['Method','Practice','All high'],K.map((k,h)=>[k,...['practice','test'].map(t=>{const a=R.reduce((s,u)=>s+u.log[e.t][t][h],0)/R.length;return F(a)+(t==='test'?'<div style="height:7px;background:#11867e;width:'+a*155+'px"></div>':'')})]))
}
for(const id of ['item','sample','step'])$(id).onchange=draw
draw()
