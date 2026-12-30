const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=['128','32','80','Noise','64','Motion','Python','Return 128'],K=['Fast','Recent','Zero','Adaptive','Equal','Base','Integrated'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],j=+$('visit').value,e=r.examples[j*3+(+$('sample').value)]
 const chart=k=>'<div style="display:flex;align-items:end;background:#eee;height:42px">'+r.log[j].map((row,i)=>'<span title="Group '+(i+1)+'" style="flex:1;height:'+row[7+k]*100+'%;background:#176c61"></span>').join('')+'</div>'
 $('trace').innerHTML='<p>Weight assigned to each forecast in this visit, averaged over channels. Each bar spans eight readings.</p>'+K.slice(0,4).map((k,i)=>'<b>'+k+'</b>'+chart(i)).join('')+
 '<p>Input with a constant ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Predictor','Forecast','Weight in Integrated'],K.map((name,i)=>[name,v(e.outputs[i]),i<4?v(e.f[i]):'output']))+
 '<details><summary>All Adaptive inputs and weights</summary>'+table(['Duration and offset','Forecast','Weight in Adaptive'],e.inner.map((p,i)=>{let d=32*2**Math.floor(i/4);return [i===12?'Zero':d+' · '+d*(i%4)/4,v(p),v(e.g[i])]}))+'</details>'
}
$('run').onchange=$('sample').onchange=$('visit').onchange=draw;draw()
$('scores').innerHTML=table(['Visit',...K],S.map((name,i)=>[name,...K.map((k,j)=>F(R.reduce((a,r)=>a+r.scores[i][j],0)/R.length))]))
