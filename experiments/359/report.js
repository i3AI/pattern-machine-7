const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Evidence','Surprise','Always','Three','Given','Full'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('skill',Array.from({length:24},(_,i)=>(i<20?'Practice ':'New ')+(i<20?i+1:i-19)));options('sample',['First','Worst Evidence error'])
function draw(){
 const j=+$('skill').value,r=R[+$('item').value],e=r.examples[j][+$('sample').value]
 $('demo').textContent='True size '+r.rank+'. Setting '+e.action+'. Meter '+F(e.truth)+'. Number of coordinates after each practice control, left to right.'
 $('chart').innerHTML=table(['Method','Measured growth'],[0,1,2,3].map(h=>[K[h],r.logs.map((v,i)=>'<span title="Control '+(i+1)+', size '+v[h][0]+'" style="display:inline-block;width:13px;margin:1px;height:'+5*v[h][0]+'px;background:'+(i===j?'#b4491a':'#11867e')+'"></span>').join('')]))
 if(j<20){const [w,a,b,m,add]=r.logs[j][0];$('decision').textContent=(r.new[j]?'New direction':'Repeated information')+', '+(r.noisy[j]?'noisy':'quiet')+' meter. Improvement '+F(a-b)+' vs required '+F(m)+'. Evidence '+(add?'expanded':'stayed')+' at size '+w+'.'}else $('decision').textContent='The message is frozen for this new control.'
 $('pairs').innerHTML=table(['Model','Forecast','Meter','Squared error'],K.map((k,i)=>[k,F(e.pred[i]),F(e.truth),F(e.loss[i])]))
 $('inputs').innerHTML=table(['Input','Values'],[['Readings',vec(e.x)],...K.map((k,i)=>[k,vec(e.codes[i])])])
 $('stats').innerHTML=table(['Method','Final size','Familiar','New'],K.map((k,i)=>[k,...['width','old','future'].map(t=>F(R.reduce((s,r)=>s+r[t][i],0)/R.length))]))
}
for(const id of ['item','sample','skill'])$(id).onchange=draw
draw()
