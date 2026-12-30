const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=['Revised','Direct','Lower','Durable','Local','Previous','Pooled'],S=['Motion 1','Python 1','Motion 2','Python 2','New rule','Forward','Linear','Reverse'],F=x=>x.toFixed(4),v=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Third','Last'])
function draw(){
 const r=R[+$('run').value],i=+$('visit').value,e=r.examples[3*i+(+$('sample').value)]
 $('trace').innerHTML='<p>Share of weight assigned to all seven upper predictions. A full bar is 100%. Orange marks the selected block.</p><div style="background:#eee;height:70px;display:flex;align-items:end">'+r.log[i].map((z,k)=>'<span title="Block '+(k+1)+' · '+F(z[7])+'" style="flex:1;margin-right:1px;background:'+(k===e.k?'#b85020':'#176c61')+';height:'+z[7]*100+'%"></span>').join('')+'</div>'+
 '<p>Block '+(e.k+1)+' · input with constant ['+v(e.x)+']. Withheld answer ['+v(e.target)+'].</p>'+
 table(['Model','Forecast'],K.map((k,j)=>[k,v(e.pred[j])]))+
 '<details><summary>Ten proposals before correction</summary>'+table(['Source','Weight','Prediction'],e.options.map((s,j)=>[['Previous','History','Zero'][j]||('Upper '+(j-2)),F(e.p[j]),v(s[0].map((_,l)=>e.x.reduce((a,b,k)=>a+b*s[k][l],0)))]))+'</details>'+
 '<details><summary>Observed pairs and upper inputs</summary>'+table(['Previous','Next'],e.seen.map((s,j)=>[v(s),v(e.truth[j])]))+table(['Older slopes','Newer slopes'],e.history[0].map((s,j)=>[v(s),v(e.history[1][j])]))+'</details>'
}
for(const id of ['run','visit','sample'])$(id).onchange=draw;draw()
const avg=(key,i,k)=>F(R.reduce((s,r)=>s+r[key][i][k],0)/R.length)
$('scores').innerHTML=table(['Model','Motion','Python',...S.slice(4).map(k=>k+' · late')],[...K,'Upper weight'].map((k,j)=>[k,...[0,1].map(i=>avg('domains',i,j)),...[0,1,2,3].map(i=>avg('late',i,j))]))
