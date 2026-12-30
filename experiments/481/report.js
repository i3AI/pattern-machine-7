const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Conditional','Raw','Residual','Random','Common','Direct','History'],F=x=>x.toFixed(4),head=['Channel',1,2,3,4,5,6,7,8],range=n=>Array.from({length:n},(_,i)=>i+1)
options('run',R.map(r=>r.seed));options('sample',range(4));options('swap',['Flip A','Flip B','Replace distractions']);options('lead',range(8))
function draw(){
 const r=R[$('run').value],a=8*Number($('sample').value),b=a+[1,2,4][+$('swap').value],j=+$('lead').value
 const ids=r.model.ids[1],color=['#136b66','#b04d23','#536ca6','#854964']
 $('trace').innerHTML='<p>Measured grouping from Raw. The top row names the hidden cause for each delay. The second shows the learned group. Colors distinguish groups.</p>'+table(['Delay',...range(8)],[['Cause',...r.kind.map(k=>'AB'[k])],['Group',...ids.map(k=>{const g=[...new Set(ids)].indexOf(k);return '<span style="display:block;color:white;text-align:center;background:'+color[g]+'">'+(g+1)+'</span>'})]])+'<p>Delay '+(j+1)+' depends on '+('AB'[r.kind[j]])+'. Raw’s message changes from '+F(r.messages[a][1][j])+' to '+F(r.messages[b][1][j])+'.</p>'+table(head,[['Initial input',...r.x[a].map(F)],['Changed input',...r.x[b].map(F)]])+'<details><summary>Earlier readings shared by both forecasts</summary>'+table(head,range(8).map(i=>['Earlier '+i,...r.h[a].slice(1+8*(i-1),1+8*i).map(F)]))+'</details>'+[a,b].map((k,l)=>'<h4>'+(l?'Changed':'Initial')+' forecasts</h4>'+table(head,[...K.map((v,m)=>[v,...r.pred[k][m][j].map(F)]),['Measured target',...r.y[k][j].map(F)]])).join('')
}
for(const id of ['run','sample','swap','lead'])$(id).onchange=draw
draw()
$('scores').innerHTML=table(['Method','Forecast error','Relevant','Irrelevant','Distractions'],K.map((v,k)=>[v,F(R.reduce((s,r)=>s+r.loss[k],0)/R.length),...[0,1,2].map(j=>F(R.reduce((s,r)=>s+r.rat[j][k],0)/R.length))]))
