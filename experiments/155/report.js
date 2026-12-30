const $=id=>document.getElementById(id)
function options(id,a){$(id).innerHTML=a.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('');$(id).value='0'}
const table=(head,body)=>'<div class="scroll"><table><tr>'+head.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+body.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</table></div>';
options('seed',DATA.rows.map(r=>r.seed))
const f=x=>x.toFixed(3),name=k=>k[0].toUpperCase()+k.slice(1),keys=Object.keys(DATA.rows[0].binary.mean)
function data(){let [w,n]=$('world').value.split(' '),r=DATA.rows[$('seed').value][w];return n?r.null:r}
function reset(){let r=data();options('task',r.tasks?r.tasks.map((_,i)=>r.tasks.length-i+' final digits'):['Unrelated']);$('item').max=(r.tasks?r.tasks[0]:r).example.test.length-1;$('item').value='0';draw()}
function draw(){
let r=data(),t=(r.tasks?r.tasks[$('task').value]:r).example,i=+$('item').value,j=t.test[i],maps=r.maps.repeat
$('demo').innerHTML='<p>First 20 names received · '+r.stream.slice(0,20).join(' ')+'</p><p>Test name '+j+' · preferred button '+t.target[i]+'. Each row shows one Repeat map. Gold marks this name. Teal marks other names grouped with it. Numbers at left count groups.</p><svg viewBox="0 0 540 '+24*maps.length+'" width="100%">'+maps.map((g,b)=>'<text x="0" y="'+(17+24*b)+'">'+new Set(g).size+'</text>'+g.map((v,n)=>'<rect x="'+(44+6*n)+'" y="'+(3+24*b)+'" width="5" height="17" fill="'+(n===j?'#d89000':v===g[j]?'#00776f':'#ddd')+'"/>').join('')).join('')+'</svg>'+table(['Model','Group counts','Weights','P(1 preferred)','Choice'],Object.entries(t.models).map(([k,m])=>{let p=m.pred[i];return [name(k),k==='oracle'?'True level':r.maps[k].map(g=>new Set(g).size).join(' · '),m.weights.map(f).join(' · '),f(p),Math.abs(p-.5)<1e-12?'Tie':+(p>.5)]}))+'<details><summary>Reward inputs and all observed names</summary>'+table(['Name','Button','Reward'],t.train.map((n,b)=>[n,t.a[b],t.reward[b]]))+'<p>'+r.stream.join(' ')+'</p></details>'
}
$('stats').innerHTML=table(['Model','Binary','Ternary'],keys.map(k=>[name(k),...['binary','ternary'].map(w=>{let a=DATA.rows.flatMap(r=>r[w].tasks);return ['accuracy','reward','error'].map(m=>f(a.reduce((s,t)=>s+t.scores[k][m],0)/a.length)).join(' / ')})]))
$('seed').onchange=$('world').onchange=reset;$('task').onchange=draw;$('item').oninput=draw;reset()
