const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Anchor','Joint','Shuffle','Lag','History','Offset','Local'],F=x=>x.toFixed(5),v=x=>x.map(F).join(', ')
options('run',['Writing then code','Code alone']);options('method',K)
function draw(){
 const r=R[+$('run').value],e=r.examples[+$('sample').value],k=+$('method').value
 let m=e.links[k%3],input=k<4?(k===1?e.last:m.m.map((_,j)=>(k===3?e.lag:e.last).reduce((s,x,i)=>s+x*m.v[i][j],0))):k===4?e.history:[]
 $('trace').innerHTML='<p>Previous eight bytes ['+e.past.join(', ')+']. Next eight ['+e.byte.join(', ')+']. The first forecast uses byte '+e.past[7]+'.</p><details open><summary>Slow input</summary><p>'+(input.length?v(input):k===5?'Recent mean only':'No slow input')+'</p></details>'+
 table(['Bit','Predicted mean error','Actual mean error','Fast forecast','Final forecast','Actual first byte'],e.target.map((a,i)=>[i+1,F(e.correction[k][i]),F(a),F(e.fast[0][i]),F(e.output[k][i]),e.bits[0][i]]))
 $('scores').innerHTML=r.score.map((s,d)=>'<h3>'+(!d&&!r.reset?'Writing':'Code')+'</h3>'+table(['Method','Fast error','Group error'],K.map((n,i)=>[n,F(s[i][0]),F(s[i][1])]))+'<p>'+K[k]+' · percent reduction in fast error, green for improvement</p>'+r.windows[d].slice(1).map((a,i)=>{let delta=100*(1-a[k][0]/a[6][0]);return '<div>Window '+(i+1)+' · '+delta.toFixed(3)+'%<div style="height:7px;background:'+(delta>0?'#187b69':'#bc5336')+';width:'+Math.min(100,Math.abs(delta)*20)+'%"></div></div>'}).join('')).join('')
}
function reset(){let r=R[+$('run').value];options('sample',r.examples.map(e=>(!r.reset&&e.t<458752?'Writing ':'Code ')+e.t));draw()}
$('run').onchange=reset;$('sample').onchange=$('method').onchange=draw;reset()
