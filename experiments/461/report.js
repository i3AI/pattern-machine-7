const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=['Motion','Python','Levels','Motion again','Python again','New','Forward','Linear','Reverse','Levels again'],A=['Signed','Flat','Last','Zero','Opposite'],B=['Signed','Removed','Opposite','Flat','Current'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Third','Eighth','Last']);options('pair',Array.from({length:16},(_,i)=>33+2*i))
function draw(){
 const r=R[$('run').value],j=+$('visit').value,e=r.examples[j*4+(+$('sample').value)],i=+$('pair').value
 const t=(names,z,y)=>table(['Source',1,2,3,4,5,6,7,8],[...names.map((v,k)=>[v,...z[k].map(F)]),['Observed',...y.map(F)]])
 $('trace').innerHTML='<p>Measured weight of the Signed proposal by block. Full height means 100%. Orange marks block '+(e.k+1)+'.</p><div style="display:flex;align-items:end;height:84px;background:#e9efee">'+r.log[j].map((x,k)=>'<span title="Block '+(k+1)+' · '+F(x[10])+'" style="flex:1;height:'+Math.max(1,x[10]*100)+'%;background:'+(k===e.k?'#b64b1c':'#147367')+'"></span>').join('')+'</div><h4>Before the block · predicted average</h4><p>Previous observed average '+(e.prev?vec(Average(e.prev)):'unavailable')+'</p>'+t(A,e.slow,e.goal)+'<h4>After 16 pairs · individual reading</h4><p>Preceding reading '+vec(e.query[i].slice(1))+'</p>'+t(B,e.pred.map(z=>z[i]),e.target[i])+'<details><summary>Recorded training inputs and lower proposals</summary><p>Previous block input to Flat</p>'+(e.prev||[]).map(vec).join('<br>')+table(['Input','Output'],e.x.map((v,k)=>[vec(v),vec(e.y[k])]))+table(['Proposal','Prediction for selected pair'],e.options.map((m,k)=>[k+1,vec(m[0].map((_,b)=>m.reduce((s,row,a)=>s+row[b]*e.query[i][a],0)))]))+'</details>'
}
function Average(rows){return rows[0].map((_,i)=>rows.reduce((s,x)=>s+x[i],0)/rows.length)}
for(const k of ['run','visit','sample','pair'])$(k).onchange=draw
draw()
const stats=[[2,-32],[9,0],[9,-32]].map(([j,k])=>Average(R.map(r=>Average(k?r.log[j].slice(k):r.log[j].slice(0,8)))))
$('scores').innerHTML=table(['Forecast','First late','Return first 8','Return late'],A.concat(B).map((a,i)=>[(i<5?'Average · ':'Individual · ')+a,...stats.map(s=>F(s[i]))]))
