const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function strip(label,v){
 return '<p>'+label+'</p><svg style="width:100%" viewBox="0 0 640 22" aria-label="'+label+'">'+v.map((x,i)=>'<rect x="'+20*i+'" y="1" width="19" height="20" fill="#e7eeed"/><rect x="'+20*i+'" y="1" width="19" height="20" opacity="'+x+'" fill="#006e6a"><title>Cell '+i+' · '+pc(x)+'</title></rect>').join('')+'</svg>';
}

const names={never:'Never buy',always:'Always buy',mask:'Buy if hidden',reliable:'Hidden and reliable',confidence:'Confidence',gain:'Measured benefit',best:'Reference'};
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),u=get('pair').value-1,c=Number(get('level').value),i=2*u+Number(c>=2),j=get('step').value,key=get('model').value,h=r.models[key][j];
 let s='<table><tr><th>Rule</th><th>Average reward</th></tr>',d='<table><tr><th>Rule</th><th>Action</th><th>Expected points</th></tr>';
 for(const [k,label] of Object.entries(names)){
 const a=mean(rows.map(x=>x.models[key][j].policies[k].reward)),v=h.policies[k].cases[c];
 s+='<tr><td>'+label+'</td><td>'+a.toFixed(4)+'<div style="height:6px;background:#006e6a;width:'+pc(a)+'"></div></td></tr>';
 d+='<tr><td>'+label+'</td><td>'+(v.decision[u]?'Buy':'Skip')+'</td><td>'+v.example[u].toFixed(3)+'</td></tr>';
 }
 get('stats').innerHTML=s+'</table>';
 let p=strip('Earlier picture',r.input[i][0])+strip('Current picture',r.input[i][1]);
 for(const [k,v] of Object.entries(r.source)){
 p+='<details><summary>Earlier training · '+(k==='copy'?'copy':'ordinary motion')+'</summary>'+[0,1].map(u=>strip('Encoder output '+(u+1),v.code[i][u])+strip('Prediction '+(u+1),v.output[i][u])+strip('Sample target',v.actual[i][u])).join('')+'</details>';
 }
 get('demo').innerHTML='<p>Measured gain · '+h.gain.toFixed(3)+'</p>'+d+'</table>'+p+strip('Forecast if revealed',h.output[2*u])+strip('Real ending in this clip',r.actual[2*u])+strip('Brake model channel 1',h.code[i][0])+strip('Brake model channel 2',h.code[i][1])+strip('Predicted probability by cell',h.output[i])+strip('True probability by cell',r.actual[i])+'<details><summary>Predicted probabilities in cell order</summary>'+h.output[i].map(pc).join(' ')+'</details>';
}
for(const id of ['trial','pair','level','model','step'])get(id).onchange=draw;
draw();
