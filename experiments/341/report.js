const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Upper','Lower','History','Raw','Mismatch'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', '),pct=x=>(100*x).toFixed(1)+'%'
options('item',R.map(r=>r.seed));options('period',['Before change','After change']);options('sample',['Reliable','Noisy','Largest noisy Upper error','Largest gain over gauge']);$('sample').value='1'
function draw(){
 const v=+$('period').value,e=R[+$('item').value].examples[4*v+(+$('sample').value)]
 $('demo').textContent='Tick '+(e.t+1)+'. Axis ['+vec(e.axis)+']. '+(e.mode?'Noisy':'Reliable')+' gauge '+F(e.gauge)+'. Meter six ticks later '+F(e.target)+'.'
 $('weights').innerHTML='<p>Upper prediction '+pct(e.weight[0])+' · Gauge '+pct(1-e.weight[0])+'</p><div style="display:flex;height:20px;background:#e0944d"><div style="background:#067c75;width:'+100*e.weight[0]+'%"></div></div>'
 $('pairs').innerHTML=table(['Method','Before gauge','Prediction weight','Combined','Meter','16 ticks ahead'],K.map((k,i)=>[k,F(e.prior[i]),pct(e.weight[i]),F(e.pred[i]),F(e.target),i<4?F(e.pred[i+7]):'—']))
 $('inputs').innerHTML=table(['Reader','One tick earlier','16 ticks earlier'],K.map((k,i)=>[k,i===4?vec(e.wrong):vec(e.states[0][i]),i===4?'—':vec(e.states[1][i])]))
 const mean=(h,i)=>F(R.reduce((s,r)=>s+r.periods[v][h].error[i],0)/R.length)
 $('stats').innerHTML=table(['Method','Reliable','Noisy','16 ticks ahead'],[...K,'Gauge','Upper alone'].map((k,i)=>[k,mean(0,i),mean(1,i),i<4?mean(2,i+7):'—']))
}
for(const id of ['item','sample','period'])$(id).onchange=draw
draw()
