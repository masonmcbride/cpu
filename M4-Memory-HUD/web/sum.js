'use strict';
// Job fields: id, worker, sampled CPU, tile words, begin/end ns, final tile,
// job sum, then 4 adjacent words from the store, check, sum and memory.
const sumView = (()=>{
 const colors={wide:'#54e4d8',packed:'#ffbd6a',neon:'#c1a3ff'};
 const names={wide:'SME2',packed:'Packed + NEON',neon:'NEON'};
 const phases=['Store','Check','Sum','Publish','Merge'];
 const lastPhase=phases.length-1;
 const type=j=>[1,5,10].includes(j[2])?'wide':j[2]<4?'neon':'packed';
 const ms=n=>(n/1e6).toFixed(3)+' ms';
 const info={
  wide:  {index:1984,batch:256,write:'Z28',load:'Z4',store:'ST1W',read:'LD1W',test:'EOR · UDOT',add:'UMLAL → ZA',delay:'Four 1 KiB batches drain in order. The low and high halves accumulate separately.'},
  packed:{index:88,batch:64,write:'Q0',load:'Q16',store:'STP',read:'LDP',test:'UABD · ORR',add:'UADALP → V30',delay:'A second pointer reads the last 256 B batch after the alternating loop drains.'},
  neon:  {index:2016,batch:32,write:'V19',load:'V23',store:'STP',read:'LDP',test:'UABD · ORR',add:'UADALP → V16',delay:'A second load supplies pairs of adjacent words to a widening 64-bit accumulator.'}
 };
 let data=null, pool, parts, jobIndex, lanes, phase=0, lane=0, single=false, wordT=0,graph;
 function reset(){
   data=null;single=false;phase=lane=0;
   lineInspector.reset();
   $('sumPanel').hidden=true;document.body.classList.remove('summing');
   $('speed').hidden=false;
 }
 function load(d){
   if(![1,2].includes(d.version)||d.jobs.length!==4096||d.total!=='9223372034707292160')throw Error('Invalid sum trace');
   data=d;kernel='UInt32 sum';pid=d.pid;
   document.body.classList.add('summing');$('sumPanel').hidden=false;
   const matrix=(name,ptr,rows,cols,size,shade)=>({name,ptr:BigInt(ptr||0),relative:!ptr,low:0,
      rows,cols,ld:cols,size,shade,len:rows*cols*size});
   pool=matrix('Scratch',d.base,96,256,4,palette[0]);
   parts=matrix('Totals',d.parts,64,64,8,palette[1]);
   const all=[pool,parts];
   const add=(ns,code,phase,live,tiles=[],job=null)=>historyList.push({t:ns/1000,code,phase,live,tiles,job});
   add(0,'B','sum',[]);
   add(d.alloc,'M','Scratch',all);
   lanes=Array.from({length:12},()=>[]);jobIndex=[];
   for(const j of [...d.jobs].sort((a,b)=>a[5]-b[5])){
      if(j.length!==24||!j.every(Number.isSafeInteger)||!lanes[j[1]]||j[0]<0||j[0]>=4096)throw Error('Invalid sample');
      jobIndex[j[0]]=historyList.length;
      lanes[j[1]].push(j);
      const path=info[type(j)], start=j[1]*2048+Math.floor(path.index/path.batch)*path.batch;
      add(j[5],'T','Job '+fmt(j[0]),all,[tile(pool,start,path.batch,'RW'),tile(parts,j[0],1,'W')],j)
   }
   lastOp=historyList.length-1;
   add(d.join,'T','Merge 4,096 sums',all,[{m:parts,r:0,c:0,w:64,h:64,op:'R'}]);
   add(d.stop,'T','Final sum checked',all);
   add(d.freed,'F','Scratch',[parts]);add(d.freed,'E','finished',[]);
   ended=true;following=false;playing=false;
   set('useful',(2**34/d.benchmark).toFixed(2));set('benchTime',ms(d.benchmark));
   $('benchTime').title='Untraced runs in ms · '+d.timings.slice(1).map(n=>(n/1e6).toFixed(3)).join(', ');
   set('total',BigInt(d.total).toLocaleString('en-US'));set('duration',ms(d.stop)+' traced');
   $('pressure').hidden=!d.elevated;
   renderGraph();rate=.001;$('speed').value='0.001';
   lineInspector.load(d,lanes,jobIndex,{info,type,names,colors},i=>{lane=i;focus(null,phase)});
   jump(Math.floor(lastOp*.4));
   focus(cur.job,0,!matchMedia('(prefers-reduced-motion: reduce)').matches);
 }
 function tile(m,index,w,op){
   return {m,r:Math.floor(index/m.cols),c:index%m.cols,w,h:1,op}
 }
 function address(j){
   return j[1]*2048+info[type(j)].index+lane
 }
 function whole(){
   single=false;phase=0;playing=following=false;jump(0);
 }
 function focus(j,step=0,animate=false){
   if(!data)return;
   j=j||cur?.job||data.jobs[0];
   following=false;single=true;phase=step;wordT=0;
   jump(jobIndex[j[0]]);playing=animate;lastTick=performance.now();
 }
 function viewTiles(){
    if(!single||!cur?.job)return cur?.tiles||[];
    const j=cur.job;
    return [phase>=3?tile(parts,j[0],1,phase===3?'W':'R'):tile(pool,address(j),1,phase?'R':'W')]
 }
 function toggle(){
   if(playing)playing=false;
   else {if(phase===lastPhase)phase=0;wordT=0;playing=true;lastTick=performance.now()}
   dirty=true
 }
 function advance(now){
    wordT+=Math.max(0,now-lastTick);lastTick=now;
    if(wordT>=1600){
      if(phase===lastPhase)playing=false;else phase++;
      wordT=0;dirty=true
    }
 }
 function bind(){
   lineInspector.bind();
   $('whole').onclick=()=>{if(data){whole();play()}};
   $('one').onclick=()=>focus(null,0,true);
   for(const [i,b] of [...$('steps').children].entries())b.onclick=()=>focus(null,i);
   for(const [i,b] of [...$('lanePick').querySelectorAll('button')].entries())b.onclick=()=>{lane=i;focus(null,phase)};
   $('job').oninput=()=>{if(data&&$('job').value!==''&&$('job').validity.valid)focus(data.jobs[+$('job').value])};
   $('job').onfocus=()=>{if(data)stopAt(pos)};
   $('job').onblur=()=>{if(data)$('job').value=cur?.job?.[0]??0};
   for(const path in colors){
     const b=$(path);b.style.setProperty('--tint',colors[path]);
     b.onclick=()=>{
        if(!data)return;
        const jobs=historyList.slice(2,lastOp+1);
        const e=jobs.slice(Math.max(0,pos-1)).concat(jobs.slice(0,Math.max(0,pos-1))).find(e=>type(e.job)===path);
        if(e)focus(e.job)
     }
   }
   $('workers').onclick=ev=>{
     if(!data)return;
     const b=$('workers').getBoundingClientRect();
     const w=clamp(Math.floor((ev.clientY-b.y)*12/b.height),0,11);
     const ns=clamp(((ev.clientX-b.x)*720/b.width-62)/588,0,1)*data.stop;
     const distance=j=>Math.max(j[4]-ns,ns-j[5],0);
     if(lanes[w].length)focus(lanes[w].reduce((a,j)=>distance(a)<distance(j)?a:j))
   };
 }
 function renderGraph(){
    graph=document.createElement('canvas');graph.width=720;graph.height=336;
    const g=graph.getContext('2d');
    g.font='21px ui-monospace,monospace';g.textBaseline='middle';
    lanes.forEach((jobs,w)=>{
       const y=w*28;
       g.fillStyle='#192a33';g.fillRect(62,y+5,588,18);
       g.fillStyle='#b2c8d2';g.textAlign='left';g.fillText('W'+w,0,y+14);
       g.textAlign='right';g.fillText(String(jobs.length),716,y+14);
       for(const j of jobs){
          g.fillStyle=colors[type(j)];
          g.fillRect(62+588*j[4]/data.stop,y+5,Math.max(.6,588*(j[5]-j[4])/data.stop),18)
       }
    });
    for(const path in colors)$(path).disabled=!data.jobs.some(j=>type(j)===path)
 }
 function render(){
    const j=cur?.job, g=$('workers').getContext('2d');
    if(!$('sumLines').hidden)lineInspector.render(j,lane,single?phase:-1);
    const x=62+588*clamp(cur.t*1000/data.stop,0,1);
    g.clearRect(0,0,720,336);g.drawImage(graph,0,0);
    g.fillStyle='#050a1188';g.fillRect(x,0,650-x,336);
    g.fillStyle='#fff';g.fillRect(x-1,0,2,336);
    if(j){g.strokeStyle='#fff';g.lineWidth=2;g.strokeRect(61,j[1]*28+2,590,24)}
    press('whole',!single);press('one',single);
    $('speed').hidden=single;
    if(single){
       $('seek').max=lastPhase;$('seek').value=phase;
       $('prev').disabled=phase===0;$('next').disabled=phase===lastPhase;
       set('event','Step '+(phase+1)+' / '+phases.length+' · illustrative pace');
       set('clock','Job '+fmt(j[0]));
       set('now','UInt32 sum  /  '+phases[phase]+'  /  worker '+j[1])
    }else{
       set('clock',(cur.t/1000).toFixed(3)+' ms');
       set('event',fmt(clamp(pos-1,0,4096))+' / 4,096 jobs');
    }
    if(document.activeElement!==$('job'))$('job').value=j?j[0]:'';
    for(const [i,b] of [...$('steps').children].entries())b.setAttribute('aria-pressed',String(single&&i===phase));
    for(const [i,b] of [...$('lanePick').querySelectorAll('button')].entries())b.setAttribute('aria-pressed',String(lane===i));
    if(!j){
      set('sampleCore',pos<=1?'Starting workers':'Workers joined');set('hexWord','');
      set('memoryAddress',pos<=1?'12 × 8 KiB  ·  96 KiB allocated':'4,096 × 8 B  ·  32 KiB of totals');
      set('instruction',pos<=1?'Each worker reuses a private buffer.':'The main thread checks every job total and both prefixes.');
      set('notes',pos<=1?'Choose a timeline bar or Follow word to inspect an integer.':'Select a bar to return to an individual job.');
      return;
    }
    const m=info[type(j)],off=address(j),n=j[8+lane];
    const p=single&&phase>=3?parts:pool,ix=p===parts?j[0]:off;
    set('sampleCore','W'+j[1]+'  ·  CPU '+j[2]+'  ·  '+names[type(j)]);
    set('hexWord','0x'+n.toString(16).padStart(8,'0').toUpperCase());
    set('memoryAddress',(p.relative?'Offset  ':'Virtual  ')+hex(p,0,ix)+'  ·  '+p.name+' +'+fmt(ix*p.size)+' B');
    set('instruction',!single?'Final tile  '+fmt(j[6])+'  →  job  '+fmt(j[7]):[
      m.store+' writes '+fmt(n)+' to worker '+j[1]+' at +'+fmt((off%2048)*4)+' B.',
      m.read+' returns '+fmt(j[12+lane])+'. '+m.test+' checks the stored value.',
      m.read+' reloads '+fmt(j[16+lane])+'. '+m.add+' contributes to '+fmt(j[6])+'.',
      'STR writes the 64-bit subtotal to part['+j[0]+']. Sixteen subtotals share this line.',
      'After all workers join, LDR reads part['+j[0]+']. The main thread checks it and adds it to the running total.'
    ][phase]);
    set('notes',single&&phase>=3?'Totals occupy a separate 32 KiB array.':single?phase===2?m.delay:'Final memory read '+fmt(j[20+lane])+' · all four sampled lanes match.':
      'CPU sampled at entry. Select Follow word to step through the final batch.');
 }


 function paint(tick){
    const j=cur?.job;
    const tint=j?colors[type(j)]:palette[0];
    function panel(x,y,w,h){
      rect(fx,x,y,w,h,'#071319fc',12);
      fx.strokeStyle='#45616a';fx.lineWidth=2;fx.beginPath();fx.roundRect(x,y,w,h,12);fx.stroke();
    }
    panel(625,154,550,303);
    if(!j){
       word(fx,900,222,'UINT32   /   '+(pos<=1?'ALLOCATE':'FINAL SUM'),25,tint,650);
       word(fx,900,293,pos<=1?'12 × 8 KiB':BigInt(data.total).toLocaleString('en-US'),35,'#ffffff',650,513);
       word(fx,900,363,pos<=1?'Private worker slices':'4,096 subtotals · checked',24);
       return;
    }
    const m=info[type(j)],step=single?phase:0;
    const publish=single&&phase>=3;
    const value=publish?j[7]:j[8+lane+step*4];
    word(fx,900,190,(single?phases[phase].toUpperCase():'WORD IN MEMORY')+'    /    W'+j[1]+'    /    '+names[type(j)],23,tint,650,505);
    word(fx,900,245,fmt(value),publish?37:43,'#fff',650,500);
    const width=publish?32:16;
    const bits=value.toString(2).padStart(width*2,'0'),dx=498/width;
    for(let i=0;i<bits.length;i++){
       const x=652+(i%width)*dx,y=282+Math.floor(i/width)*42;
       rect(fx,x,y,dx-3,34,bits[i]==='1'?tint:'#21333e',3);
       word(fx,x+(dx-3)/2,y+17,bits[i],publish?16:21,bits[i]==='1'?'#08202a':'#a3b7c3',650);
    }
    const loc='W'+j[1]+' +'+fmt((address(j)%2048)*4)+' B';
    const from=[m.write+' · '+m.store,loc,loc,'Job '+fmt(j[0]),'part['+j[0]+']'];
    const to=[loc,m.load+' · check',m.load+' · add','part['+j[0]+']','LDR · main thread'];
    const caption=single?from[phase]+'  →  '+to[phase]:m.write+'  →  '+loc+'  →  '+m.load;
    word(fx,900,409,caption,25,'#dfedf2',550,508);
    // The register taps have values but no individual hardware timestamps.
    phases.forEach((_,i)=>rect(fx,655+99*i,438,92,4,single&&phase===i?tint:'#38515c',2));
    panel(527,1141,746,135);
    word(fx,900,1170,'96 KiB scratch    ·    32 KiB job totals',24,'#dfedf2',600);
    word(fx,900,1214,'12 WORKERS    /    4,294,967,296 WORDS',23,tint,600);
    word(fx,900,1250,'PACKAGE POSITIONS & CACHE PATHS ARE ILLUSTRATIVE',18,'#a0b6c0',500,690);
    // Mark the sampled CPU class, without implying thread affinity.
    const e=j[2]<4, right=j[2]>=8;
    const x=right?906:650,y=e?1010:826,h=e?111:173;
    fx.strokeStyle=tint;fx.lineWidth=3;fx.strokeRect(x,y,244,h);
    rect(fx,x+7,y+8,230,40,'#081820f7',5);
    word(fx,x+122,y+29,'CPU '+j[2]+'   ·   W'+j[1],23,tint,660,218);
 }
 return {reset,load,bind,render,paint,viewTiles,toggle,advance,focus,whole,lastPhase,
   get visible(){return !!data}, get single(){return single},get phase(){return phase}};
})();

