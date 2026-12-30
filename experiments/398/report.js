const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Evidence','Fixed','Always','Raw','Known'],F=x=>x.toFixed(4),vec=a=>a.map(F).join(', ')
options('item',R.map(r=>r.seed));options('sample',['First','101st','501st','Worst B for Evidence']);options('port',['New B','Repeat A','Noise'])
function draw(){
 const r=R[$('item').value],e=r.examples[$('sample').value],j=[r.B,r.A,r.N][$('port').value]
 $('info').textContent='Step '+e.t+' · command '+F(e.cmd[j])+' · '+(j===r.N?'no relationship':'change at '+r.onset[j]+', true delay '+r.lag[j])+'. Old command '+F(e.cmd[3])+', prediction '+F(e.old)+', target '+F(e.oldtarget)
 $('pairs').innerHTML=table(['Reader','Delay','Actual input products including command','Prediction','Target'],K.map((k,i)=>[k,r.delays[i][j],vec(e.inputs[i][j]),F(e.pred[i][j]),F(e.truth[j])]))
 $('ins').innerHTML=table(['Probe','Average model','Reading'],e.x.map((x,i)=>[vec(x),F(e.base[i]),F(e.measured[i])]))
 const bar=(v,c)=>'<div style="height:7px;background:'+c+';width:'+Math.min(100,Math.max(0,v*100))+'%"></div>'
 $('chart').innerHTML=table(['Step','Candidate','Gain / minimum','Decision'],r.checks.map(([t,p,l,g,c,a])=>[t,p===r.B?'B':p===r.A?'A':'Noise',F(g)+' / '+F(c)+bar(g,'teal')+bar(c,'orange'),a?'Add':'Keep']))
 $('stats').innerHTML=table(['Mean squared error','B','A','Noise'],K.map((k,i)=>[k,...['B','A','N'].map(p=>F(R.reduce((s,x)=>s+x.score[i][x[p]],0)/R.length))]))
}
for(const id of ['item','sample','port'])$(id).onchange=draw
draw()
