// Exercise the offline controls without network access or a browser.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=path.join(__dirname,'..');
const index=fs.readFileSync(path.join(root,'index.html'),'utf8');
for(const folder of fs.readdirSync(path.join(root,'experiments')).filter(n=>/^\d+$/.test(n))){
 const rel='experiments/'+folder+'/report.html', file=path.join(root,rel);
 assert(index.includes('href="'+rel+'"'));
 if(process.argv.length>2 && !process.argv.slice(2).includes(folder))continue;
 const html=fs.readFileSync(file,'utf8');
 const tags=[...html.matchAll(/<section id="(objectives|setup|results|lessons|next)">/g)].map(m=>m[1]);
 assert.deepEqual(tags,['objectives','setup','results','lessons','next']);
 const elements={};
 function mock(){
   return {innerHTML:'',textContent:'',children:[],selectedIndex:0,value:'0',append(x){this.children.push(x)},setAttribute(){},querySelectorAll(){return []}};
 }
 for(const [,id] of html.matchAll(/ id="([^"]+)"/g)){assert(!elements[id],id);elements[id]=mock()}
 for(const [,url] of html.matchAll(/href="([^"]+)"/g)){
  if(url.startsWith('https:')) continue;
  const [target,frag]=url.split('#');
  const linked=target?fs.readFileSync(path.resolve(path.dirname(file),target),'utf8'):html;
  if(frag)assert(linked.includes('id="'+frag+'"'),url)
 }
 if(folder==='001')continue;
 for(const [,id,options] of html.matchAll(/<select id="([^"]+)">([\s\S]*?)<\/select>/g)){
   elements[id].innerHTML=options;
   const first=options.match(/<option(?: value="([^"]+)")?[^>]*>([^<]*)/);
   elements[id].value=first?(first[1]||first[2]):'30';
 }
 if(folder==='002') elements.finish.value=9;
 elements.examples.dataset={exp:folder};
 if(elements.exRun){
   elements.exRun.value=String(JSON.parse(fs.readFileSync(path.join(root,'experiments',folder,'results.json')))[0].seed);
 }
 if(folder==='009'){elements.run.value='80';elements.pattern.value='000001'}
 const doc={getElementById:id=>elements[id]||null,createElement:mock};
 const script=html.split('<script>')[1].split('</script>')[0];
 vm.runInNewContext(script,{document:doc});
 function check(){
   for(const [id,el] of Object.entries(elements)){
     assert(!/NaN|undefined|Infinity/.test(el.innerHTML+' '+el.textContent),folder+' '+id)
   }
 }
 check();
 for(const el of Object.values(elements)){
   if(el.onclick){el.onclick();check()}
   for(const button of el.children)if(button.onclick){button.onclick();check()}
   if(el.onchange||el.oninput){
    const opts=[...el.innerHTML.matchAll(/<option(?: value="([^"]+)")?[^>]*>([^<]*)/g)];
    opts.forEach((m,i)=>{el.value=m[1]||m[2];el.selectedIndex=i;(el.onchange||el.oninput)();check()})
   }
 }
 console.log(folder,'links, five sections and controls OK');
}
