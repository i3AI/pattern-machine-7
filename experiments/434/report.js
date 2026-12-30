const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Combined','Local','Delayed','Reversed','Equal','Flat'],S=['Slow','Previous mean','Cumulative mean'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', '),V=['First motion','First code','Return to motion','Return to code']
options('run',R.map(r=>r.seed));options('sample',['First','Block 129','Last']);options('visit',V);options('clock',['Fast','Slow']);options('axis',[1,2,3,4,5,6,7,8])
function draw(){
 const r=R[+$('run').value],j=+$('visit').value,e=r.examples[j*3+(+$('sample').value)],a=+$('axis').value,c=e.clocks[+$('clock').value],q=r.queries[j%2]
 $('trace').innerHTML='<p>Block '+e.t+' · first input including constant ['+v(e.x)+']. Slow input ['+v(e.u)+']. Delayed forecast ['+v(e.lag)+'].</p>'+
 table(['Forecast','Prediction','Actual'],K.map((name,i)=>[name,v(e.pred[i]),v(e.target)]).concat(S.map((name,i)=>[name,v(e.upper[i]),v(e.mean)])))+
 '<p>Combined slow weights ['+v(e.gains[0])+']. Estimated group error variances ['+v(e.var)+'].</p><details><summary>Rules for selected clock and direction</summary>'+table(['Rule','Weight','Forecast before combining','Actual'],c.candidates.map((p,i)=>[i+1,F(c.alpha[i][a]),v(p),v(+$('clock').value?e.mean:e.target)]))+'</details>'+
 '<h4>New question · '+V[2+j%2]+'</h4><p>First scored return group. Input with constant, last fast and next slow predictions ['+v(q.x)+'].</p>'+table(['Reader','Mean absolute change forecast','Actual'],['Fast alone','Fast and slow'].map((s,i)=>[s,v(q.pred[i]),v(q.target)]))
 const avg=(key,i)=>R.reduce((s,r)=>s+r[key][j][i],0)/R.length
 $('scores').innerHTML='<p>'+V[j]+'</p>'+table(['Method','Early','Late','Late error'],K.concat(S).map((name,i)=>[name,F(avg('early',i)),F(avg('score',i)),'<div style="height:9px;background:#197969;width:'+100*avg('score',i)+'%"></div>']))
}
for(const id of ['run','sample','visit','clock','axis'])$(id).onchange=draw
draw()
