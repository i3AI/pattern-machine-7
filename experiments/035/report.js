const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function strip(label,v){
 return '<p>'+label+'</p><svg style="width:100%" viewBox="0 0 640 22" aria-label="'+label+'">'+v.map((x,i)=>'<rect x="'+20*i+'" y="1" width="19" height="20" fill="#e7eeed"/><rect x="'+20*i+'" y="1" width="19" height="20" opacity="'+x+'" fill="#006e6a"><title>Cell '+i+' · '+pc(x)+'</title></rect>').join('')+'</svg>';
}

const names={tune:'Update motion',predictive:'Frozen motion',copy:'Frozen copy',scratch:'Scratch',random:'Random'};
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=2*(get('pair').value-1)+Number(get('level').value),j=get('step').value,h=r.models[get('model').value][j];
 let s='<table><tr><th>Model</th><th>Error</th><th>Accuracy</th><th>Missing error</th><th>Possible mass</th><th>Peak</th></tr>';
 for(const [key,label] of Object.entries(names)){
 const a=rows.map(x=>x.models[key][j]);
 s+='<tr><td>'+label+'</td>'+['error','acc','missing','mass','peak'].map(k=>'<td>'+pc(mean(a.map(x=>x[k])))+'</td>').join('')+'</tr>';
 }
 get('stats').innerHTML='<div class="scroll">'+s+'</table></div>';
 let p=strip('Earlier picture',r.input[i][0])+strip('Current picture',r.input[i][1]);
 for(const [k,v] of Object.entries(r.source)){
 p+='<details><summary>Earlier training · '+(k==='copy'?'copy':'ordinary motion')+'</summary>'+[0,1].map(u=>strip('Encoder output '+(u+1),v.code[i][u])+strip('Prediction '+(u+1),v.output[i][u])+strip('Sample target',v.actual[i][u])).join('')+'</details>';
 }
 get('demo').innerHTML=p+strip('Brake model channel 1',h.code[i][0])+strip('Brake model channel 2',h.code[i][1])+strip('Predicted probability by cell',h.output[i])+strip('True probability by cell',r.actual[i])+'<details><summary>Predicted probabilities in cell order</summary>'+h.output[i].map(pc).join(' ')+'</details>';
}
for(const id of ['trial','pair','level','model','step'])get(id).onchange=draw;
draw();
