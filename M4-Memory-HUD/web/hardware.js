'use strict';
// Time-aligned system measurements. Never assign a system counter to a tile.
const hardware=(()=>{
 let config,windows,last,clusters,shown,report;
 function reset(){
    report=config=last=shown=null;windows=[];clusters=[];
    $('fabric').replaceChildren();$('expandBar').replaceChildren();
 }
 function ingest(p){
    if(p[0]==='C'){
       const [e1,e2,p1,p2,line,available,pace]=p.slice(2).map(Number);
       if(!(e1>0&&p1>0&&e2>0&&p2>0&&line>0))return;
       config={e1,e2,p1,p2,line,available,pace};
       clusters=[block(0,'Efficiency','EACC0',e1,e2),block(1,'Performance 0','PACC0',p1,p2),block(2,'Performance 1','PACC1',p1,p2)];
       return;
    }
    if(!config)return;
    const [_,t,start,load,...channels]=p;
    const cpu=load.split(',').map(Number);
    if(!(Number(start)<Number(t))||cpu.length!==12||channels.length!==12||
       cpu.some(x=>!Number.isInteger(x)||x< -1||x>100))throw Error('Invalid CPU interval');
    const hist=channels.map(x=>{
       if(x==='-')return null;
       const values=x.split(',').map(Number);
       if(values.length!==32||values.some(n=>n<0||!Number.isSafeInteger(n)))throw Error('Invalid traffic histogram');
       let sum=values.reduce((s,n)=>s+n,0),hits=0;
       if(!sum)return null;
       const p90=values.findIndex(n=>(hits+=n)>=.9*sum)+1;
       return {values,sum,p90};
    });
    windows.push({t:+t,start:+start,cpu,hist});
 }
 function block(id,name,channel,l1,l2){
    const root=el('div','cluster');
    const title=el('div','hwLine clusterTitle');
    title.append(el('strong','',name),el('span','',channel));
    root.append(title);
    const rows=[];
    for(const stage of ['Controller  ·  DCS','Fabric  ·  AF']){
       const layer=el('div','side');
       const bus=el('div','bus');
       bus.title='Read direction toward CPU, write direction toward memory. Motion has no time scale.';
       bus.append(el('i','down'),el('i','up'));
       layer.append(bus,el('div','layerName',stage));
       for(const read of [true,false]){
          const line=el('div','wave '+(read?'read':'write'));
          const graph=el('canvas','histogram'),value=el('b','');
          graph.width=384;graph.height=64;
          line.append(el('span','',read?'↓  Read':'↑  Write'),graph,value);
          rows.push({line,graph,value,read});layer.append(line);
       }
       root.append(layer);
    }
    const gap=el('div','gap','SLC  ·  unmeasured');
    const l2row=el('div','hwLine level');
    l2row.append(el('strong','','Shared L2'),el('span','',bytes(l2)));
    const l2strip=el('div','levelStrip'),fill=el('i','');
    fill.style.width=100*l2/Math.max(config.p2,config.e2)+'%';
    l2strip.append(fill);
    const l1row=el('div','hwLine level');
    l1row.append(el('strong','','L1 data per core'),el('span','',bytes(l1)));
    const cores=el('div','coreGroup');
    const members=Array.from({length:4},(_,j)=>{
       const cpu=4*id+j;
       const card=el('div','core'),mark=el('div','levelStrip'),bar=el('i','');
       bar.style.width=100*l1/Math.max(config.p1,config.e1)+'%';
       mark.append(bar);
       const use=el('b','');
       card.append(mark,el('span','','CPU '+cpu),use);
       card.title='CPU '+cpu+' · '+bytes(l1)+' L1D capacity · system busy time over the sample window';
       cores.append(card);
       return {cpu,card,use};
    });
    const counters=el('div','missRow');
    const counts=['Load miss','Store miss','Writeback'].map(label=>{
       const item=el('div',''),num=el('b','','—');
       item.append(el('span','',label),num);counters.append(item);
       return num;
    });
    root.append(gap,l2row,l2strip,l1row,cores,counters);
    $('fabric').append(root);
    return {members,rows,counts};
 }
 function bandwidth(row,h){
    const {line,graph,value,read}=row,ctx=graph.getContext('2d');
    const arrow=line.parentNode.querySelector(read?'.down':'.up');
    arrow.classList.toggle('signal',!!h);
    ctx.clearRect(0,0,384,64);
    value.textContent=h?h.p90:'—';
    line.title=h?fmt(h.sum)+' observations · 90th percentile band '+h.p90+' GB/s':'No observations';
    graph.setAttribute('aria-label',line.title);
    for(let i=0;i<32;i++){
       ctx.fillStyle=i%8===0?'#283b49':'#1d303d';
       ctx.fillRect(i*12,0,9,64);
       if(!h?.values[i])continue;
       const height=64*h.values[i]/h.sum;
       ctx.fillStyle=read?'#62ead7':'#ffbd78';
       ctx.fillRect(i*12,64-height,9,height);
    }
    graph.onpointermove=e=>{
       if(!h)return;
       const r=graph.getBoundingClientRect();
       const k=clamp(Math.floor((e.clientX-r.left)*32/r.width),0,31);
       const tip=$('hover');
       tip.textContent=`${read?'Read':'Write'}  /  Band ${k+1} GB/s\n${fmt(h.values[k])} of ${fmt(h.sum)} observations  ·  ${(100*h.values[k]/h.sum).toFixed(1)}%`;
       tip.hidden=false;tip.style.left=clamp(e.clientX+10,4,innerWidth-tip.offsetWidth-5)+'px';
       tip.style.top=(e.clientY+14)+'px';
    };
    graph.onpointerleave=()=>$('hover').hidden=true;
 }
 function capacity(ms,ram,resident,unknown,selected){
    set('ramTitle','Unified memory  /  '+(ram?bytes(ram):'unknown capacity'));
    set('ramTotal',bytes(nbytes)+' matrices  ·  '+(ram?(nbytes*100/ram).toFixed(3)+'%':'—'));
    set('ramRatio',(unknown?'≥ ':'')+bytes(resident)+' resident  ·  1 rectangle = '+(ram?bytes(ram/24):'—'));
    if(ms!==shown){
       shown=ms;
       const ctx=$('trueSize').getContext('2d');
       ctx.fillStyle='#223440';ctx.fillRect(0,0,2400,120);
       // 8 columns × 3 rows. Allocation order is a size comparison only.
       let x=0;
       for(const m of ms){
          if(!ram)break;
          let left=m.len*7200/ram;
          ctx.fillStyle=m.shade;
          while(left>1e-8){
             const width=Math.min(2400-x%2400,left);
             ctx.fillRect(x%2400,40*Math.floor(x/2400),width,40);
             x+=width;left-=width;
          }
       }
       ctx.fillStyle='#0c1821';
       for(let i=1;i<8;i++)ctx.fillRect(i*300-1,0,2,120);
       for(let i=1;i<3;i++)ctx.fillRect(0,i*40-1,2400,2);
       $('expandBar').replaceChildren(...ms.map(m=>{
          const button=el('button','chunk',m.len/nbytes>.05?m.name:'');
          button.style.width=100*m.len/nbytes+'%';
          button.style.setProperty('--tint',m.shade);
          button.title=m.name+' · '+bytes(m.len)+' · '+hex(m);
          button.onclick=()=>pageView.select(m,0);
          return button;
       }));
    }
    for(let i=0;i<ms.length;i++){
       const part=$('expandBar').children[i];
       part.classList.toggle('accessed',!!region(ms[i]));
       part.setAttribute('aria-pressed',String(ms[i]===selected));
    }
    set('addressLine',selected?selected.name+'  ·  '+bytes(selected.len)+'  ·  '+(selected.relative?'buffer offset ':'virtual base ')+hex(selected):'No mappings');
    set('enlargement',nbytes&&ram?'Matrix share enlarged '+(ram/nbytes).toFixed(1)+'×':'');
 }
 function draw(ms,when,ram,resident,unknown,selected){
    capacity(ms,ram,resident,unknown,selected);
    $('fabric').classList.toggle('moving',playing||active&&following&&connected);
    if(!config){
       set('hwPeriod','Waiting for M4 Pro hardware data');
       set('tileTitle','');set('caller','');set('tileBytes','');set('tileScope','');
       return;
    }
    let low=0,high=windows.length;
    while(low<high){const j=(low+high)>>1;if(windows[j].t<=when)low=j+1;else high=j}
    const w=windows[low-1];
    const totals=['H','E','F'].includes(cur?.code);
    const samples=report&&(totals?report.total:report.windows[w?.t]);
    set('sampleScope',report?(totals?'L1D · all process samples':'L1D · process samples in interval'):
        active?'L1D counts after Instruments export':'No L1D recording');
    if(w!==last){
       set('hwPeriod',(config.pace?'Paced  ·  ':'')+(w?`${(w.start/1e6).toFixed(3)}–${(w.t/1e6).toFixed(3)} s`:'Awaiting first sample')+
           (!config.available||w&&!w.hist.some(Boolean)?'  ·  No traffic data':''));
       for(let i=0;i<3;i++){
          const cluster=clusters[i];
          cluster.rows.forEach((row,j)=>bandwidth(row,w?.hist[i*4+j]));
          for(const {cpu,use} of cluster.members){
             const amount=w?.cpu[cpu]??-1;
             use.textContent=amount>=0?amount+'%':'—';
          }
       }
       last=w;
    }
    for(const cluster of clusters){
       const sums=[0,0,0,0];
       for(const {cpu,card} of cluster.members){
          const counts=samples?.[cpu];
          if(counts)counts.forEach((val,i)=>sums[i]+=val);
          card.classList.toggle('isCaller',cpu===cur?.cpu);
          card.title='CPU '+cpu+' · system busy time'+(counts?.[0]?
           '\nProcess samples '+fmt(counts[0])+'\nLoad misses '+fmt(counts[1])+'\nStore misses '+fmt(counts[2])+'\nDirty writebacks '+fmt(counts[3]):'\nNo L1D samples');
       }
       cluster.counts.forEach((target,j)=>{
          const value=sums[0]?fmt(sums[j+1]):'—';
          if(target.textContent!==value)target.textContent=value;
          target.title=sums[0]?fmt(sums[0])+' Instruments samples':'No samples';
       });
    }
    const touched=cur?.tiles||[];
    const footprint=touched.reduce((n,t)=>n+t.w*t.h*t.m.size,0);
    set('tileTitle',touched.length?touched.map(t=>t.m.name+' '+t.op+' '+bytes(t.w*t.h*t.m.size)).join('   ·   '):cur?.code==='H'?'Matrices live · compute finished':ms.length?'Mapped buffers':'No active tile');
    set('tileBytes',touched.length?bytes(footprint)+' tile footprint':'');
    set('tileScope',touched.length?'Tile size  /  one P-core L1D  =  '+(footprint/config.p1).toFixed(2)+'×':'CPU percentages show system busy time');
    set('caller',cur?.cpu>=0?'Caller at tile end  ·  CPU '+cur.cpu:'Cache line  ·  '+bytes(config.line));
 }
 function counters(data){
    if(!Array.isArray(data.total)||data.total.length!==12||!data.windows)throw Error('Invalid Instruments sample set');
    report=data;
 }
 return {reset,ingest,draw,counters,get sampled(){return !!report}};
})();
