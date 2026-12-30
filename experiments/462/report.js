const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,S=['Motion','Python','Levels','Motion again','Python again','New','Forward','Linear','Reverse','Levels again'],A=['Bank','Snapshots','Rolling','Lifetime','Reversed','Zero','Frozen'],B=['Bank','Snapshots','Rolling','Removed','Current','Reversed'],F=x=>x.toFixed(3),vec=x=>x.map(F).join(', ')
options('run',R.map(r=>r.seed));options('visit',S);options('sample',['First','Fourth','Eighth','Last']);options('pair',Array.from({length:16},(_,i)=>33+2*i))
function name(x){return x[14]===0?'Zero':x[14]>x[16]?'Rolling':'Stored '+x[14]}
function draw(){
 const r=R[$('run').value],j=+$('visit').value,e=r.examples[j*4+(+$('sample').value)],i=+$('pair').value
 const t=(names,z,y)=>table(['Source',1,2,3,4,5,6,7,8],[...names.map((v,k)=>[v,...z[k].map(F)]),['Observed',...y.map(F)]])
 $('trace').innerHTML='<p>Each stripe is one choice. Orange means Rolling, green a stored rule, gray zero. The black line marks block '+(e.k+1)+' · '+name(r.log[j][e.k])+'.</p><div style="display:flex;height:42px">'+r.log[j].map((x,k)=>'<span title="Block '+(k+1)+' · '+name(x)+'" style="flex:1;background:'+(x[14]===0?'#a0a8ab':x[14]>x[16]?'#c55e2a':'#147367')+';border-bottom:'+(k===e.k?'7px solid #182b36':'none')+'"></span>').join('')+'</div><h4>Predicted averages</h4><p>Previous means, oldest first. Zero initializes empty history.</p>'+e.h.map(vec).join('<br>')+t(A,e.slow,e.goal)+(j===9?'':'<p>Frozen follows Bank until the last visit.</p>')+'<h4>Individual forecasts</h4><p>Preceding input '+vec(e.query[i].slice(1))+'</p>'+t(B,e.pred.map(z=>z[i]),e.target[i])+'<details><summary>Selection errors and first 16 training pairs</summary>'+table(['Candidate','Recent squared error sum'],e.err.map((x,k)=>[k===0?'Zero':k===e.err.length-1?'Rolling':'Stored '+k,F(x)]))+table(['Input','Output'],e.x.map((v,k)=>[vec(v),vec(e.y[k])]))+'</details>'
}
function Average(rows){return rows[0].map((_,i)=>rows.reduce((s,x)=>s+x[i],0)/rows.length)}
for(const k of ['run','visit','sample','pair'])$(k).onchange=draw
$('visit').value='9';$('sample').value='1';draw()
const stats=[[2,-32],[9,0,3],[9,3,8],[9,-32]].map(([j,k,last])=>Average(R.map(r=>Average(r.log[j].slice(k,last)))))
$('scores').innerHTML=table(['Forecast','First late','Return 1–3','Return 4–8','Return late'],A.concat(B,['Hindsight']).map((a,i)=>[(i<7||i===13?'Average · ':'Individual · ')+a,...stats.map(s=>i===13&&s===stats[0]?'–':F(s[i]))]))
