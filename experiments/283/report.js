const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
const R=DATA.rows,K=Object.keys(R[0].models),names=['north','south','west','east'],walls=v=>names.filter((_,i)=>v&(1<<i)).join(' + ')||'open',pct=x=>(100*x).toFixed(2)+'%'
options('item',R.map(r=>r.seed));options('sample',[1,2,3,4,5,6]);$('item').value='15';$('sample').value='4'
function draw(){
 const r=R[$('item').value],j=Number($('sample').value),y=r.target[j]
 $('demo').innerHTML='<div style="display:flex;align-items:center;flex-wrap:wrap;gap:10px">'+[...r.views[j],y].map((v,i)=>'<div><svg width="68" height="68" viewBox="0 0 68 68" aria-label="'+walls(v)+'"><rect x="4" y="4" width="60" height="60" fill="'+(i===3?'#a4dbcb':'#e6eef3')+'"/><circle cx="34" cy="34" r="6" fill="#275375"/>'+['M4 4H64','M4 64H64','M4 4V64','M64 4V64'].map((d,a)=>v&(1<<a)?'<path d="'+d+'" stroke="#142930" stroke-width="6"/>':'').join('')+'</svg><br>'+walls(v)+'</div>'+(i<3?'<b>try '+names[r.actions[j][i]]+' →</b>':'')).join('')+'</div>'
 $('pairs').innerHTML=table(['Method','Most likely walls','Probability of actual view','Ideal'],K.map(k=>{let m=r.models[k],p=m.pred[j];return [k,walls(p.indexOf(Math.max(...p))),pct(p[y]),pct(m.ideal[j][y])]}))
}
$('stats').innerHTML=table(['Method','Mean messages seen','Observed bits','Ideal bits'],K.map(k=>[k,...['codes','loss','risk'].map(a=>(R.reduce((s,r)=>s+r.models[k][a],0)/20).toFixed(a==='codes'?1:4))]))
$('item').onchange=draw;$('sample').onchange=draw;draw()
