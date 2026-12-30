const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Gain','Surprise','Magnitude','Alternate','Shared','Local','Both','Hindsight'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',['First','First switch','Midway after switch','Largest Gain error']);options('sw',Array.from({length:23},(_,i)=>i+1))
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],l=r.log[e.t-10240],q=(1+(+$('sw').value))*256
 $('trace').innerHTML='<p>Group '+e.t+' · first probe of eight</p>'+table(['Sensor','Probe','Forecast','Reading'],e.x.map((x,i)=>[i+1,v(x),F(e.local[i][0]),F(e.y[i][0])]))+
 '<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+']. Current two numbers ['+v(e.private)+'].</p>'+
 table(['Device','Training coordinates','Command × response = feedback','Direction'],r.demo.map((d,j)=>['AB'[j],v(d.slice(0,2)),F(d[2])+' × '+F(d[3])+' = '+F(d[4]),v(d.slice(5))]))+
 table(['Device','Command, product','Remote prediction','Shared inputs','Shared prediction','Local prediction','Actual'],e.inputs.map((a,j)=>['AB'[j],v(a[0]),F(l[15+j]),v(a[1]),F(l[17+j]),F(l[13+j]),F(e.target[j])]))+
 table(['Rule','Requests A, B','Served','Predictions A, B','Actual A, B'],K.map((k,i)=>[k,i<2?v(l.slice(4+i*2,6+i*2)):'—',i<4?'AB'[l[8+i]]+(!i&&l[12]?' random':''):['Both','Neither','Both',e.pred[i][0]===l[15]?'A':'B'][i-4],v(e.pred[i]),v(e.target)]))
 $('strip').innerHTML=K.slice(0,4).map((k,i)=>'<p>'+k+' · first 64 groups</p><div style="display:flex;gap:1px">'+r.log.slice(q,q+64).map((a,t)=>'<span title="Offset '+t+' served '+'AB'[a[8+i]]+'" style="height:20px;flex:1;background:'+(a[8+i]===q/256%2?'#298475':'#c35142')+'"></span>').join('')+'</div>').join('')
}
for(const id of ['run','sample','sw'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','Mean squared error A','B','Sum'],K.map((k,i)=>{let [a,b]=[0,1].map(j=>R.reduce((s,r)=>s+r.score[i][j],0)/R.length);return [k,F(a),F(b),F(a+b)]}))
