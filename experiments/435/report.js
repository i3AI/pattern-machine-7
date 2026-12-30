const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Blend','Fast','Endpoint','Stale','Reversed','Equal','Flat','Simple','Repeat'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', '),V=['First motion','First code','Return to motion','Return to code']
options('run',R.map(r=>r.seed));options('sample',['First','Block 129','Last']);options('visit',V);options('axis',[1,2,3,4,5,6,7,8]);options('lead',[8,4,1])
function draw(){
 const r=R[+$('run').value],j=+$('visit').value,e=r.examples[j*3+(+$('sample').value)],a=+$('axis').value,k=2-(+$('lead').value),lead=[1,4,8][k]
 $('trace').innerHTML='<p>Block '+e.t+' · same target in every row. Most recent reading for Fast ['+v(e.x[k])+']. Endpoint input with constant ['+v(e.endpoint)+']. Its blending weights by channel ['+v(e.weights[0][k])+'].</p>'+
 table(['Method','Forecast','Measured eighth reading'],K.map((name,i)=>[name,v(e.outputs[i][k]),v(e.target)]))+
 '<details><summary>Endpoint rules and weights</summary>'+table(['Rule','Weight','Prediction','Actual'],e.rules.map((p,i)=>[i+1,F(e.alpha[i][a]),v(p),v(e.target)]))+'</details>'
 const avg=(key,i)=>R.reduce((s,r)=>s+r[key][j][k][i],0)/R.length
 $('scores').innerHTML='<p>'+V[j]+' · '+lead+' step lead. Mean weight on Endpoint '+F(R.reduce((s,r)=>s+r.weight[j][k],0)/R.length)+'.</p>'+table(['Method','Early','Late','Late error'],K.map((name,i)=>[name,F(avg('early',i)),F(avg('score',i)),'<div style="height:9px;background:#197969;width:'+Math.min(100,50*avg('score',i))+'%"></div>']))
}
for(const id of ['run','sample','visit','lead','axis'])$(id).onchange=draw
draw()
