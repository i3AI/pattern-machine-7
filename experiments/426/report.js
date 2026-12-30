const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Anchor','Local','Frozen','FixedMap','Joint','Shuffle','Display','Blind','Information'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('sample',R[0].examples.map(e=>e.t));options('device',['A','B']);options('period',['Late','Recovery','Change','Early'])
function bank(e,upper){return table(['Sensor','Input','Prediction','Actual'],e.x.map((x,i)=>[i+1,v(x),v(e.local[i]),v(e.y[i])]))+(upper?'<p>Upper input ['+v(e.z.slice(0,4))+'] predicted ['+v(e.upper)+']. Observed ['+v(e.z.slice(4))+'].</p>':'')}
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=+$('device').value,p=3-(+$('period').value)
 $('trace').innerHTML='<h4>First probe of eight</h4>'+bank(e.probe,false)+'<p>28 smoothed products ['+v(e.raw)+']</p><h4>Independent display · observed for evaluation</h4>'+bank(e.motion[j],true)+
 table(['Method','Translation input','Estimated coordinates','Observed'],e.models.map((m,i)=>[K[i],i===4?'All 28 above':v(m.m.map((_,b)=>e.raw.reduce((s,x,a)=>s+x*m.v[a][b],0))),v(e.messages[i].slice(j*2,j*2+2)),v(e.messages[6].slice(j*2,j*2+2))]))+
 table(['Reader','Command and products','Prediction','Actual'],K.map((name,i)=>[name,v(e.inputs[j][i]),F(e.pred[i][j]),F(e.target[j])]))
 $('scores').innerHTML=table(['Method','A','B','Combined'],K.map((name,i)=>{let [a,b]=[0,1].map(q=>R.reduce((s,r)=>s+r.score[p][i][q],0)/R.length);return [name,F(a),F(b),'<div style="background:#298475;height:12px;width:'+100*(a+b)+'%"></div>'+F(a+b)]}))
}
for(const id of ['run','sample','device','period'])$(id).onchange=draw
draw()
