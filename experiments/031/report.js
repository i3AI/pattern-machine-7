const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function strip(label,v){
 return '<p>'+label+'</p><svg style="width:100%" viewBox="0 0 640 22" aria-label="'+label+'">'+v.map((x,i)=>'<rect x="'+20*i+'" y="1" width="19" height="20" fill="#e7eeed"/><rect x="'+20*i+'" y="1" width="19" height="20" opacity="'+x+'" fill="#006e6a"><title>Cell '+i+' · '+pc(x)+'</title></rect>').join('')+'</svg>';
}
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=get('item').value-1,t=get('task').value,k=get('model').value,m=r[t][k];
 let s='<table><tr><th>Method</th><th>Exact frame</th><th>Cell error</th></tr>';
 for(const [key,label] of Object.entries({local4:'Repeated',direct:'Direct',wide:'Wider direct',oracle:'True earlier frames',random4:'Untrained'})){
 const a=rows.map(x=>x[t][key]),e=mean(a.map(x=>x.acc));
 s+='<tr><td>'+label+'</td><td>'+pc(e)+'<div style="height:6px;background:#006e6a;width:'+pc(e)+'"></div></td><td>'+pc(mean(a.map(x=>x.error)))+'</td></tr>';
 }
 get('stats').innerHTML=s+'</table>';
 get('demo').innerHTML=strip('Earlier input',m.input[i][0])+strip('Later input',m.input[i][1])+strip('Prediction · darker means more likely',m.output[i])+strip('Actual lights',m.actual[i])+'<details><summary>Cell values in order</summary>'+[...m.input[i],m.output[i],m.actual[i]].map(v=>'<p>'+v.map(x=>x.toFixed(3)).join(' ')+'</p>').join('')+'</details>';
}
for(const id of ['task','trial','model','item'])get(id).onchange=draw;
draw();
