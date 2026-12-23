'use strict';
// A row is a range of program addresses. It makes no claim about cache tags.
// Each job retains four taps and (v2) checks the entire active span at exit.
const lineInspector=(()=>{
 const cells=32, rows=[], words=[], bits=[], stages=[];
 let data,lanes,order,paths,choose,perCore,all,prefix;
 function view(on){
    $('sumLines').hidden=!on;
    for(const id of ['art','scales','routes'])$(id).hidden=on;
    document.querySelector('.key').hidden=on;
    press('lineView',on);press('chipView',!on);
    $('hover').hidden=true;dirty=true;drawn=null;
    if(!on)resize();
 }
 function reset(){
    if($('batchView').open)$('batchView').close();
    if(data)view(false);
    data=lanes=order=all=prefix=null;
    $('sumViews').hidden=true;
    for(const row of rows)row.job=undefined;
 }
 function load(trace,workers,jobIndex,meta,select){
    data=trace;lanes=workers;order=jobIndex;paths=meta;choose=select;
    perCore=false;
    all=data.l1?.reduce((a,r)=>a.map((x,k)=>x+r[k]),[0,0,0,0]);
    let running=0n;
    prefix=data.jobs.map(j=>running+=BigInt(j[7]));
    if(String(running)!==data.total)throw Error('Job totals do not match the full sum');
    $('sumViews').hidden=false;view(true);
 }
 function bind(){
    bindBatches();
    new ResizeObserver(drawBus).observe($('wordBus'));
    $('lineView').onclick=()=>view(true);
    $('chipView').onclick=()=>view(false);
    $('allCPUs').onclick=()=>{perCore=false;dirty=true};
    $('entryCPU').onclick=()=>{perCore=true;dirty=true};
    for(let w=0;w<12;w++){
       const b=el('button','workerRow'), strip=el('span','lineStrip');
       const row={b,strip,id:el('span','rowID'),job:undefined};
       for(let k=0;k<64;k++)strip.append(el('i',''));
       b.append(el('span','','W'+w),strip,row.id);
       b.onclick=()=>{if(row.job)sumView.focus(row.job)};
       b.onpointermove=e=>tip(row,e);
       b.onpointerleave=()=>$('hover').hidden=true;
       $('lineMap').append(b);rows.push(row);
    }
    for(const b of document.querySelectorAll('#registers button,#partial button')){
       const step=stages.length;
       b.onclick=()=>sumView.focus(null,step);
       stages.push(b);
    }
    for(let k=0;k<cells;k++){
       const b=el('button','',String(k));
       b.onclick=()=>choose(k%4);
       $('wordLine').append(b);words.push(b);
       const bit=el('i','');$('binaryWord').append(bit);bits.push(bit);
    }
 }
 function tip(row,e){
    const rect=row.strip.getBoundingClientRect();
    const k=Math.floor((e.clientX-rect.left)*64/rect.width), j=row.job, box=$('hover');
    if(!j||k<0||k>=64){box.hidden=true;return}
    const span=paths.type(j)==='packed'?128:2048;
    const start=(j[0]+1)*2**20-span+k*cells;
    const used=k*cells<span;
    box.textContent='W'+j[1]+'  /  Line '+k+'  /  Scratch +'+fmt(j[1]*8192+k*128)+' B\n'+
      (used?(data.version===2?'Checked':'Expected')+' at job end  '+fmt(start)+'–'+fmt(start+31):
      'Outside this job’s scratch footprint');
    box.hidden=false;
    box.style.left=clamp(e.clientX+14,4,innerWidth-box.offsetWidth-4)+'px';
    box.style.top=(e.clientY+box.offsetHeight+18<innerHeight?e.clientY+14:e.clientY-box.offsetHeight-8)+'px';
 }
 function latest(group){
    let low=0,high=group.length;
    while(low<high){
       const mid=(low+high)>>1;
       if(order[group[mid][0]]<=pos)low=mid+1;else high=mid;
    }
    return group[low-1]||null;
 }
 function map(selected){
    const released=cur.code==='F'||cur.code==='E';
    set('mapTime',released?'Released':(cur.t/1000).toFixed(3)+' ms · job ends');
    rows.forEach((row,w)=>{
       const j=released?null:latest(lanes[w]);
       row.b.setAttribute('aria-pressed',String(!!j&&j===selected));
       if(j===row.job)return;
       row.job=j;row.b.disabled=!j;
       const type=j&&paths.type(j), active=!j?0:type==='packed'?4:64;
       row.b.style.setProperty('--path',j?paths.colors[type]:'#263640');
       row.b.setAttribute('aria-label','Worker '+w+(j?', job '+j[0]+', '+paths.names[type]+', '+active+' lines':', no completed job'));
       row.id.textContent=j?paths.names[type].split(' ')[0]:'—';
       if(row.type!==type){
          const line=j&&Math.floor(paths.info[type].index/cells);
          for(let i=0;i<64;i++){
             row.strip.children[i].className=i>=active?'':i===line?'sampled':'used';
          }
       }
       row.type=type;
    });
 }
 function counters(j){
    const cpu=j?.[2], config=data.cache, filter=perCore&&!!j;
    const counts=filter?data.l1?.[cpu]:all;
    const size=key=>config?.[key]?bytes(config[key]):'—';
    press('entryCPU',filter);press('allCPUs',!filter);
    $('entryCPU').disabled=!j||!data.l1;
    set('entryCPU',j?'CPU '+cpu:'Entry CPU');
    set('counterScope',counts?.[0]?fmt(counts[0])+' samples · full trace':'No samples');
    ['sumLoad','sumStore','sumWrite'].forEach((id,k)=>set(id,counts?.[0]?fmt(counts[k+1]):'—'));
    set('sumL1',j?size(cpu<4?'e1':'p1'):'—');
    set('sumL2',j?size(cpu<4?'e2':'p2'):'—');
    set('lineScope',(j?'CPU '+cpu+' sizes at entry. ':'')+'Counts include tracing. A pending store or cache may supply a load. The source is unknown.');
 }
 function drawBus(){
    const svg=$('wordBus'), slot=$('wordLine').querySelector('[aria-pressed=true]');
    if(!slot||!svg.clientWidth)return;
    const left=svg.getBoundingClientRect().left;
    const mid=el=>{const r=el.getBoundingClientRect();return r.left+r.width/2-left};
    const x=mid(slot), active=stages.findIndex(b=>b.getAttribute('aria-pressed')==='true');
    for(let i=0;i<3;i++){
       const start=mid(stages[i]);
       svg.children[i].setAttribute('d','M'+start+' 0 V14 H'+x+' V32');
    }
    const a=active>=0&&active<3?mid(stages[active]):null;
    $('transfer').setAttribute('d',a===null?'':active===0?'M'+a+' 0 V14 H'+x+' V31':'M'+x+' 32 V14 H'+a+' V1');
    $('direction').setAttribute('d',a===null?'':active===0?'M'+(x-5)+' 25 l5 5 l5 -5':'M'+(a-5)+' 7 l5 -5 l5 5');
 }
 function flow(j,lane,phase){
    const type=paths.type(j), m=paths.info[type], k=m.index%cells+lane;
    const line=Math.floor(m.index/cells), first=j[20]-m.index%cells;
    const n=j[16+lane], slot=j[0]%16, pair=lane&~1;
    const root=$('wordFlow');
    root.style.setProperty('--path',paths.colors[type]);
    root.classList.toggle('moving',playing&&phase>=0);
    set('flowTitle','W'+j[1]+'  /  '+paths.names[type]);
    set('flowSize',(type==='packed'?'2 × 256 B slots · 4 lines':'8 KiB ring · 64 lines')+' · -O3 assembly');
    set('flowOffset','Line '+line+'  /  +'+fmt(line*128)+' B');
    const label=[m.write+' · '+m.store,m.read+' · '+m.load,m.read+' · '+m.load];
    stages.forEach((b,i)=>{
       b.setAttribute('aria-pressed',String(i===phase));
       if(i<3){
          b.querySelector('b').textContent=label[i];
          b.querySelector('code').textContent=fmt(j[8+4*i+lane]);
       }
    });
    // Only the four adjacent captured words are selectable. Other cells show
    // the checked, consecutive sequence at the final readback (v1 inferred).
    words.forEach((b,i)=>{
       const tap=i>=k-lane&&i<k-lane+4;
       b.disabled=!tap;b.setAttribute('aria-pressed',String(i===k));
       b.title='Word '+i+' · '+fmt(first+i)+(tap?' · captured':data.version===2?' · checked at job end':' · inferred');
       b.setAttribute('aria-label',b.title);
    });
    set('wordLabel','Word '+k+'  ·  +'+(k*4)+' B in line');
    set('readback','Readback  '+fmt(j[20+lane])+'  ✓');
    const binary=n.toString(2).padStart(32,'0');
    bits.forEach((b,i)=>{
       b.textContent=binary[i];b.className=binary[i]==='1'?'lit':'';
       b.title='Bit '+(31-i)+' · '+(binary[i]==='1'?fmt(2**(31-i)):0);
    });
    const math=[
      'Store '+bytes(type==='wide'?256:32)+' including this word. '+(type==='packed'?'Two slots alternate.':'The write pointer wraps at 8 KiB.'),
      m.test+'  ·  '+fmt(j[8+lane])+' and '+fmt(j[12+lane])+' match. The sum uses a separate load.',
      m.add+'  ·  '+(type==='wide'?fmt(n&65535)+' + ('+fmt(n>>>16)+' << 16) = '+fmt(n):
          fmt(j[16+pair])+' + '+fmt(j[17+pair])+' = '+fmt(j[16+pair]+j[17+pair])+' into lane '+(lane>>1)),
      'STR  ·  part['+j[0]+'] occupies slot '+slot+' in totals line '+Math.floor(j[0]/16)+'  ·  16 × 8 B',
      'LDR + ADD  ·  '+fmt(prefix[j[0]-1]??0n)+' + '+fmt(j[7])+' = '+fmt(prefix[j[0]])
    ];
    set('wordMath',phase<0?'Select a worker or a stage to follow these four sampled words.':math[phase]);
    stages[3].querySelector('b').textContent=fmt(j[7]);
    stages[4].querySelector('b').textContent=fmt(prefix[j[0]]);
    stages[3].querySelector('span').textContent='4 · Publish part['+j[0]+']';
    stages[4].querySelector('span').textContent='5 · Merge through job '+j[0];
    drawBus();
 }
 // Model the address sequence, including the fill and drain. Only the
 // final contents and four captured operands per job have trace evidence.
 function bindBatches(){
    const dialog=$('batchView'),grid=$('batchGrid'),seek=$('batchSeek');
    let timer,iteration,batches,lines,slots,delay,base,choice;
    for(let i=0;i<64;i++){
       const b=el('button','',String(i));
       b.onclick=()=>{pause();choice=i;draw()};
       grid.append(b);
    }
    function pause(){
       clearInterval(timer);timer=null;
       set('batchPlay',iteration===+seek.max?'Replay':'Play');
    }
    function draw(){
       seek.value=iteration;
       const store=iteration<batches?iteration:null, read=iteration>=delay?iteration-delay:null;
       const last=Math.min(iteration,batches-1);
       function access(b){
          if(b===null)return '—';
          const start=b%slots*lines;
          return 'Batch '+b+' · '+(lines===1?'line '+start:'lines '+start+'–'+(start+lines-1));
       }
       set('writeBatch',access(store));set('readBatch',access(read));
       const focus=choice??((store??read)%slots*lines);
       for(let i=0;i<64;i++){
          const slot=Math.floor(i/lines), b=grid.children[i];
          const outside=slot>=slots;
          const idx=last-(last-slot+slots)%slots;
          const first=base+(idx*lines+i%lines)*32;
          const state=outside?'Outside the active buffer':idx<0?'Not yet written in this tile':
             'Batch '+idx+' · words '+fmt(first)+'–'+fmt(first+31);
          b.title='Line '+i+' · '+state;
          b.classList.toggle('written',!outside&&idx>=0);
          b.classList.toggle('write',store!==null&&slot===store%slots);
          b.classList.toggle('read',read!==null&&slot===read%slots);
          b.setAttribute('aria-pressed',String(focus===i));
          if(i===focus)set('batchInfo','Line '+i+' · worker bytes '+fmt(i*128)+'–'+fmt(i*128+127)+' · '+state);
       }
       set('batchNum','Iteration '+(iteration+1)+' / '+(+seek.max+1));
       set('batchMode',store===null?'Drain remaining sums':read===null?'Fill buffer':delay?'Overlapping batches':'Same batch');
       $('batchPrev').disabled=iteration===0;
       $('batchNext').disabled=iteration===+seek.max;
       if(iteration===+seek.max)pause();
    }
    function step(i){
       iteration=i;choice=null;pause();draw();
    }
    function play(){
       if(timer)return pause();
       if(iteration===+seek.max)step(0);
       set('batchPlay','Pause');
       timer=setInterval(()=>{iteration++;draw()},180);
    }
    $('showBatches').onclick=()=>{
       const j=cur?.job;
       if(!j)return;
       stopAt(pos);
       const kind=paths.type(j),meta=paths.info[kind];
       lines=meta.batch/32;
       batches=j[3]/meta.batch;
       slots=kind==='packed'?2:64/lines;
       delay=kind==='wide'?4:kind==='packed'?1:0;
       base=(j[0]+1)*2**20-j[3];
       set('batchTitle','W'+j[1]+' · '+paths.names[kind]+' · Job '+fmt(j[0]));
       set('batchDescription',{
          wide:'Write and check 1 KiB at a time. The sum pointer trails by four batches, or 4 KiB. After the last store, four batches remain to sum.',
          packed:'Alternate between two 256-byte slots. While one slot is written and checked, the previous slot feeds the sum. The last slot is read once more to finish.',
          neon:'Each batch uses one 128-byte line. The loop interleaves stores, checks and sum loads in groups of eight words, then moves to the next line.'
       }[kind]);
       seek.max=batches+delay-1;step(0);dialog.showModal();
       if(!matchMedia('(prefers-reduced-motion: reduce)').matches)play();
    };
    seek.oninput=()=>step(+seek.value);
    $('batchPlay').onclick=play;
    $('batchPrev').onclick=()=>step(Math.max(0,iteration-1));
    $('batchNext').onclick=()=>step(Math.min(+seek.max,iteration+1));
    $('lastStore').onclick=()=>step(batches-1);
    $('lastLoad').onclick=()=>step(+seek.max);
    dialog.onclose=pause;
    dialog.onkeydown=e=>{
       if(e.target===seek)return;
       if(e.key==='ArrowLeft')$('batchPrev').click();
       if(e.key==='ArrowRight')$('batchNext').click();
    };
 }
 function render(j,lane,phase){
    map(j);counters(j);
    $('wordFlow').hidden=!j;$('boundary').hidden=!!j;
    if(j)flow(j,lane,phase);
    else set('boundary',pos<=1?'Allocating 12 worker slices. The first job has yet to finish.':
       'Workers joined · 4,096 subtotals in 32 KiB · '+fmt(BigInt(data.total)));
 }
 return {bind,reset,load,render};
})();
