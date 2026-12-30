const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Shared','Additive','Flat','Single','Shortcut','Raw','Nearest','Known','Zero'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('split',['New recording','Continuation']);options('sample',['First','Second','Last'])
function draw(){
 const r=R[+$('run').value],j=1-(+$('split').value),e=r.examples[3*j+(+$('sample').value)]
 const grid=n=>'<div style="display:grid;grid-template-columns:repeat(8,1fr);gap:2px">'+r.weights[0].slice(64*n,64*n+64).map(([w])=>'<span title="'+F(w)+'" style="text-align:center;font-size:11px;padding:4px 0;background:rgba('+(w>=0?'32,142,126':'197,94,32')+','+Math.min(1,Math.abs(w))+')">'+w.toFixed(2)+'</span>').join('')+'</div>'
 $('trace').innerHTML='<p>Actual order for this run is '+(r.reverse?'newer then older':'older then newer')+'. Each square shows a learned weight connecting two intermediate sensor indices. Green is positive and orange is negative. Matching indices form the diagonal.</p><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(295px,1fr));gap:15px"><div>Older then newer'+grid(0)+'</div><div>Newer then older'+grid(1)+'</div></div>'+
 '<p>Forecast block '+(e.i+1)+' · preceding reading ['+v(e.x)+']. Actual next reading ['+v(e.target)+'].</p>'+
 table(['Model','Prediction','First row of predicted transformation'],K.map((name,i)=>[name,v(e.out[i]),v(e.maps[i][0])]))+
 '<p>True first row ['+v(e.truth[0])+'].</p><details><summary>Inputs for the upper models</summary>'+['Older slopes','Newer slopes','Older raw products','Newer raw products'].map((label,i)=>'<p>'+label+'</p>'+table(['Row','Values'],[...e.s,...e.c][i].map((a,k)=>[k+1,v(a)]))).join('')+'</details>'
}
$('run').onchange=$('split').onchange=$('sample').onchange=draw;draw()
const avg=(i,j,k)=>F(R.reduce((s,r)=>s+r.logs[j].reduce((a,b)=>a+b[i][k],0)/r.logs[j].length,0)/R.length)
$('scores').innerHTML=table(['Model','Continuation','New recording','New · slope error'],K.map((name,i)=>[name,avg(i,0,0),avg(i,1,0),avg(i,1,1)]))
