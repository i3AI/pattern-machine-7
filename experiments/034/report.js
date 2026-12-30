const get=id=>document.getElementById(id),rows=DATA.rows,pc=x=>(100*x).toFixed(2)+'%',mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
get('trial').innerHTML=rows.map(r=>'<option>'+r.seed+'</option>').join('');
get('trial').value=String(rows[0].seed);
function strip(label,v){
 return '<p>'+label+'</p><svg style="width:100%" viewBox="0 0 640 22" aria-label="'+label+'">'+v.map((x,i)=>'<rect x="'+20*i+'" y="1" width="19" height="20" fill="#e7eeed"/><rect x="'+20*i+'" y="1" width="19" height="20" opacity="'+x+'" fill="#006e6a"><title>Cell '+i+' · '+pc(x)+'</title></rect>').join('')+'</svg>';
}

const names={bitsbroad:'Bits · five frames',bitstarget:'Bits · final only',bitsdirect:'Bits · direct',softbroad:'Continuous · five frames',softtarget:'Continuous · final only',softdirect:'Continuous · direct'};
function draw(){
 const r=rows.find(x=>x.seed==get('trial').value),i=2*(get('pair').value-3)+Number(get('level').value),m=r.models[get('model').value],h=m.final;
 let s='<table><tr><th>Input</th><th>Different</th><th>Exact</th><th>Both</th><th>Error</th></tr>';
 for(const [key,label] of Object.entries(names)){
 const a=rows.map(x=>x.models[key]),e=mean(a.map(x=>x.final.paired));
 s+='<tr><td>'+label+'</td><td>'+pc(mean(a.map(x=>x.different)))+'</td><td>'+pc(mean(a.map(x=>x.final.exact)))+'</td><td>'+pc(e)+'<div style="height:6px;background:#006e6a;width:'+pc(e)+'"></div></td><td>'+pc(mean(a.map(x=>x.final.error)))+'</td></tr>';
 }
 get('stats').innerHTML=s+'</table>';
 let p=strip('Observed tick 0',r.raw[i][0])+strip('Observed tick 1',r.raw[i][1]);
 p+=strip('Message channel 1',m.input[i][0])+strip('Message channel 2',m.input[i][1]);
 if(m.source){
 const times=get('model').value.endsWith('broad')?[2,3,4,5,6]:[7,7,7,7,7];
 p+='<details><summary>First decoder predictions and targets</summary>'+times.map((t,u)=>strip('Predicted tick '+t,m.source.output[i][u])+strip('Actual',m.source.actual[i][u])).join('')+'</details>';
 }
 get('demo').innerHTML=p+strip('Predicted tick 7',h.output[i][0])+strip('Actual tick 7',h.actual[i][0]);
}
for(const id of ['trial','pair','level','model'])get(id).onchange=draw;
draw();
