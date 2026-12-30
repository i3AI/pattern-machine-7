const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,F=x=>x.toFixed(4),v=x=>x.map(F).join(', '),S=['128','32','80','Noise','64'],K=[...[32,64,128].flatMap(d=>[0,1,2,3].map(i=>d+' · offset '+(d*i/4))), 'Zero','Equal','Aligned','Adaptive']
options('run',R.map(r=>r.seed));options('sample',R[0].examples.map(e=>S[Math.floor(e.t/4096)]+' · reading '+(1+e.t%4096)))
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],j=Math.floor(e.t/4096)
 const mass=(a,i)=>a.slice(i*4,i*4+4).reduce((x,y)=>x+y,0)
 $('trace').innerHTML='<p>Share of forecast weight across this stretch. Each bar averages eight readings. The first true change follows '+r.offsets[j]+' readings (zero for noise).</p>'+
 ['32','64','128','Zero'].map((k,i)=>'<b>'+k+'</b><div style="display:flex;align-items:end;height:35px;background:#eee">'+r.weight[j].map((a,t)=>'<span style="flex:1;height:'+100*mass(a,i)+'%;background:'+(t===e.t%4096/8?'#b34920':'#176c61')+'"></span>').join('')+'</div>').join('')+
 '<p>Input with a constant ['+v(e.x)+']. Actual next reading ['+v(e.y)+'].</p>'+
 table(['Predictor','Forecast','Weight per channel'],K.map((name,i)=>[name,v(e.pred[i]),i<13?v(e.weights[i]):'comparison or output']))
}
$('run').onchange=$('sample').onchange=draw;draw()
$('scores').innerHTML=table(['Error',...S],K.map((k,i)=>[k,...S.map((s,j)=>F(R.reduce((a,r)=>a+r.scores[j][i],0)/R.length))]))
