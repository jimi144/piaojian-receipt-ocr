'use strict';

// 训练器是进度的唯一来源。浏览器只负责展示，可随时关闭、重新打开或切换轮次。
const TrainingPanel=(()=>{
 const names=['feedback','random'];
 const metrics={
   box:{label:'定位损失',key:'detector',field:'loss',digits:4,help:'越低表示训练票上的框越贴近标注。'},
   ap:{label:'mAP@0.5',key:'detector',field:'ap',digits:4,help:'越高越好。逐轮验证的是当轮权重，最终结果以保存的最佳模型为准。'},
   ocr:{label:'OCR 损失',key:'recognizer',field:'loss',digits:5,help:'越低越好。第 0 轮是微调前的起点，识别头训练结束后一次写入。'}
 };
 const pad=n=>String(n).padStart(2,'0');
 function duration(seconds){
   const s=Math.max(0,Math.floor(seconds));
   return (s>=3600?pad(Math.floor(s/3600))+':':'')+pad(Math.floor(s/60)%60)+':'+pad(s%60);
 }
 const hour=t=>new Date(t*1000).toLocaleTimeString('zh-CN',{hour12:false});
 const short=t=>esc(t.split('-')[0].toUpperCase());
 function stage(s){
   const current=names.find(k=>s.monitor.arms[k].tag===s.model);
   const who=current?arms[current]+'组':'';
   if(s.status==='failed')return who+'训练中断';
   if(s.status==='done')return '两组微调与验证已完成';
   if(s.step==='detector')return who+'正在微调 YOLO 定位模型';
   if(s.step==='recognizer')return who+(s.monitor.arms[current]?.ocr_epoch===s.monitor.ocr_total?'正在导出 OCR 模型':'正在微调 OCR 识别头');
   return {ap:'正在验证金额框',infer:'正在验证整票金额与耗时',finish:'正在保存本轮结果'}[s.step]||s.label||'正在核对训练数据';
 }

 function track(label,count,total,active,detail){
   const pending=active&&count===0;
   const message=pending?'共 '+total+' 轮':(active?'已完成 ':'')+count+' / '+total+' 轮';
   const status=detail||message;
   return `<div class="tm-track">
     <div class="tm-pair"><span>${label}</span><span class="tm-count">${status}</span></div>
     <div class="tm-line${pending?' tm-wait':''}" role="progressbar" aria-label="${label}" aria-valuemin="0"
       aria-valuemax="${total}" ${pending?'':'aria-valuenow="'+count+'"'} aria-valuetext="${status}">
       <i style="width:${pending?32:Math.min(100,count/total*100)}%"></i>
     </div>
   </div>`;
 }
 function arm(s,k){
   const m=s.monitor,a=m.arms[k];
   const focus=s.model===a.tag&&s.status==='running';
   const det=focus&&s.step==='detector'&&!a.det_done;
   const ocr=focus&&s.step==='recognizer'&&!a.sealed;
   const batch=a.batch;
   let phase='等待训练';
   if(a.sealed)phase='已完成';
   else if(s.status==='failed'&&s.model===a.tag)phase=(s.step==='detector'?'YOLO':'OCR')+' 中断';
   else if(det){
     phase=a.det_epoch===m.det_total?'保存定位模型':'YOLO 微调中';
     if(batch&&batch.epoch>a.det_epoch)phase='第 '+batch.epoch+' 轮 · 批次 '+batch.batch+' / '+batch.total;
   }else if(ocr)phase=a.ocr_epoch===m.ocr_total?'正在导出':'OCR 微调中';
   else if(a.det_done)phase='等待 OCR 微调';
   return `<div class="tm-group tm-${k}${det||ocr?' tm-current':''}">
     <div class="tm-pair tm-arm-title">
       <h3><i></i>${arms[k]}组 <small>${short(a.parent)} → ${short(a.tag)}</small></h3>
       <span class="tm-phase${a.sealed?' tm-sealed':''}">${a.sealed?'<svg aria-hidden="true"><use href="#icon-check"/></svg>':''}${phase}</span>
     </div>
     ${track('YOLO 金额定位',a.det_epoch,m.det_total,det,!a.det_epoch&&det&&!batch?'启动中 · 共 '+m.det_total+' 轮':'')}
     ${track('OCR 数字识别',a.ocr_epoch,m.ocr_total,ocr,ocr&&!a.ocr_epoch?'微调中 · 共 '+m.ocr_total+' 轮':'')}
   </div>`;
 }
 function bottom(s,history){
   const m=s.monitor;
   if(s.status==='failed')return `<p class="tm-problem">${esc(s.message||'请检查训练日志后重试。')}</p>`;
   if(s.status==='done'&&history){
     const scores=names.map(k=>{
       const r=history.models[m.arms[k].tag],d=r.delta.joint;
       const change=d===0?'持平':(d>0?'多 ':'少 ')+Math.abs(d)+' 张';
       return `<span class="tm-score tm-${k}">${arms[k]}组 <b>${r.joint} / ${r.n}</b> <small>比 ${short(r.parent)} ${change}</small></span>`;
     });
     return `<div class="tm-scoreline"><strong>框和金额都正确</strong>${scores.join('')}</div>`;
   }
   const feedback=m.arms.feedback;
   let hint='两组共用一块显卡，先训练反馈组，再训练随机组。';
   if(s.step==='detector'&&s.model===feedback.tag)hint='定位训练完成后，将继续微调反馈组的 OCR 识别头。';
   if(s.step==='recognizer')hint='识别头训练结束后会一次写入各轮损失。';
   if(feedback.sealed&&s.step==='detector')hint='反馈组已完成，随机组完成后将一起验证。';
   if(s.step==='ap')hint='正在对比新旧模型的定位效果。';
   if(s.step==='infer')hint=`已验证 ${m.evaluated} / ${m.eval_total} 个版本，包含微调前的模型。`;
   if(s.step==='finish'||m.eval_done)hint='已完成验证，正在保存模型与验证记录。';
   if(s.step==='extra15')hint='训练及 6 张开发验证用时 '+duration(m.elapsed)+'。15 张扩展验证单独计时。';
   return `<div class="tm-next">${hint}</div>`;
 }

 // 以真实轮数为横轴，两组共享同一刻度。缺失的轮次不填 0，也不连线。
 function scale(values){
   const lo=Math.min(...values),hi=Math.max(...values);
   const want=Math.max(hi-lo,hi*0.04,1e-6)/3.8;
   const unit=10**Math.floor(Math.log10(want));
   const step=unit*[1,2,2.5,5,10].find(v=>v>=want/unit);
   let low=Math.floor(lo/step),high=Math.ceil(hi/step);
   if(high-low<2){low=Math.max(0,low-1);high++}
   const digits=Math.max(0,-Math.floor(Math.log10(step)))+(step===2.5*unit?1:0);
   const ticks=[];
   for(let i=low;i<=high;i++)ticks.push({value:i*step,label:(i*step).toFixed(digits)});
   return {ticks,min:low*step,max:high*step};
 }
 function chart(host){
   const box=host.querySelector('.tm-chart'),canvas=box.querySelector('.tm-canvas');
   const values=box.querySelector('.tm-values'),help=box.querySelector('p');
   let m,metric='box',cursor=null,layout=null,series,points,signature,latest;
   function inspect(epoch){
     cursor=epoch;
     const i=cursor??latest;
     const line=canvas.querySelector('.tm-marker');
     line.setAttribute('transform','translate('+layout.x(i)+',0)');
     const numbers=names.map(k=>{
       const pt=series[k].find(p=>p.epoch===i);
       const marker=line.querySelector('.tm-'+k);
       marker.setAttribute('visibility',pt?'visible':'hidden');
       if(pt)marker.setAttribute('cy',layout.y(pt[metrics[metric].field]));
       const number=pt?pt[metrics[metric].field].toFixed(metrics[metric].digits):'—';
       return `<span class="tm-${k}"><i></i>${arms[k]}组 <b>${number}</b></span>`;
     });
     values.innerHTML='<span>第 '+i+' 轮</span>'+numbers.join('');
     canvas.setAttribute('aria-valuenow',i);
     canvas.setAttribute('aria-valuetext',values.innerText.replace(/\n/g,'，'));
   }
   function draw(force=false){
     const w=canvas.clientWidth;
     if(!w||!m)return;
     const def=metrics[metric];
     series=Object.fromEntries(names.map(k=>[k,m.arms[k][def.key].filter(p=>Number.isFinite(p[def.field]))]));
     const next=JSON.stringify([w,metric,series]);
     if(!force&&next===signature)return;
     signature=next;
     help.textContent=def.help;
     for(const b of box.querySelectorAll('[data-metric]'))b.setAttribute('aria-pressed',String(metric===b.dataset.metric));
     const data=Object.values(series).flat();
     points=[...new Set(data.map(p=>p.epoch))].sort((a,b)=>a-b);
     // 第二组刚起跑时，默认比较双方都已完成的最近一轮。仍可手动查看第一组后续轮次。
     latest=points.filter(i=>names.every(k=>series[k].some(p=>p.epoch===i))).at(-1)??points.at(-1);
     values.hidden=!points.length;
     canvas.classList.toggle('tm-empty',!points.length);
     if(!points.length){
       layout=null;
       for(const attr of ['tabindex','role','aria-valuemin','aria-valuemax','aria-valuenow','aria-valuetext','aria-label'])canvas.removeAttribute(attr);
       canvas.textContent=metric==='ocr'?'等待识别头训练完成':'等待 YOLO 写入首轮结果';
       return;
     }
     const {ticks,min,max}=scale(data.map(p=>p[def.field]));
     const h=canvas.clientHeight||164,left=12+Math.max(...ticks.map(t=>t.label.length))*7,right=w-13,top=12,end=h-24;
     const first=metric==='ocr'?0:1,limit=metric==='ocr'?m.ocr_total:m.det_total;
     const x=i=>left+(i-first)*(right-left)/Math.max(1,limit-first),y=v=>top+(max-v)*(end-top)/(max-min);
     layout={x,y};
     let svg=ticks.map(t=>`<path class="tm-grid" d="M${left} ${y(t.value)}H${right}"/>
       <text x="${left-9}" y="${y(t.value)+4}" text-anchor="end">${t.label}</text>`).join('');
     const skip=right-left<(limit-first)*26?2:1;
     for(let i=first;i<=limit;i++)
       if(i===first||i===limit||(i%skip===0&&i-first>=skip&&limit-i>=skip))
         svg+=`<text x="${x(i)}" y="${h-4}" text-anchor="middle">${i}</text>`;
     for(const k of names){
       const path=series[k].map((p,i,ary)=>(p.epoch===ary[i-1]?.epoch+1?'L':'M')+x(p.epoch)+' '+y(p[def.field])).join('');
       const dots=series[k].map(p=>`<circle cx="${x(p.epoch)}" cy="${y(p[def.field])}" r="2.8"/>`).join('');
       if(path)svg+=`<g class="tm-${k}"><path d="${path}"/>${dots}</g>`;
     }
     svg+=`<g class="tm-marker"><path d="M0 ${top}V${end}"/>${names.map(k=>`<circle class="tm-${k}" cx="0" r="4.7"/>`).join('')}</g>`;
     canvas.innerHTML=`<svg class="tm-plot" aria-hidden="true" viewBox="0 0 ${w} ${h}">${svg}</svg>`;
     canvas.tabIndex=0;
     canvas.setAttribute('role','slider');
     canvas.setAttribute('aria-label',def.label+'，按左右方向键查看各轮数值');
     canvas.setAttribute('aria-valuemin',points[0]);
     canvas.setAttribute('aria-valuemax',points.at(-1));
     inspect(points.includes(cursor)?cursor:null);
   }
   box.onclick=e=>{
     const choice=e.target.closest('[data-metric]')?.dataset.metric;
     if(choice&&choice!==metric){metric=choice;cursor=null;draw()}
   };
   function point(e){
     if(!layout)return;
     const local=e.clientX-canvas.getBoundingClientRect().left;
     const dist=i=>Math.abs(layout.x(i)-local);
     inspect(points.reduce((best,i)=>dist(i)<dist(best)?i:best));
   }
   canvas.onpointerdown=point;
   canvas.onpointermove=e=>{if(e.pointerType==='mouse')point(e)};
   canvas.onpointerleave=e=>{if(layout&&e.pointerType==='mouse')inspect(null)};
   canvas.onkeydown=e=>{
     if(!layout)return;
     const at=points.indexOf(cursor??latest);
     const i={ArrowLeft:at-1,ArrowRight:at+1,Home:0,End:points.length-1}[e.key];
     if(i!==undefined){e.preventDefault();inspect(points[Math.max(0,Math.min(i,points.length-1))])}
   };
   canvas.onblur=()=>{if(layout)inspect(null)};
   const resize=new ResizeObserver(()=>draw());
   resize.observe(canvas);
   return (data,changed)=>{m=data;if(changed)cursor=null;draw(changed)};
 }

 function mount(host){
   const controls=Object.entries(metrics).map(([id,d])=>`<button type="button" data-metric="${id}">${d.label}</button>`);
   host.innerHTML=`<div class="tm-head">
     <div class="tm-heading"><h2 aria-live="polite"></h2><p></p></div>
     <div class="tm-time"><div><span></span><b></b></div><small></small></div>
   </div>
   <div class="tm-body">
     <div class="tm-arms"></div>
     <div class="tm-chart">
       <div class="tm-pair tm-chart-title"><h3>训练曲线</h3>
         <div class="tm-pick" role="group" aria-label="曲线指标">${controls.join('')}</div>
       </div>
       <div class="tm-values"></div><div class="tm-canvas"></div><p></p>
     </div>
   </div>
   <div class="tm-bottom"><div class="tm-result"></div><div class="buttons"></div></div>`;
   return {update:chart(host)};
 }
 const cache=new WeakMap();
 function render(host,n,s,h,options={}){
   if(!s?.monitor){host.hidden=true;return}
   host.hidden=false;
   if(!cache.has(host))cache.set(host,mount(host));
   const local=cache.get(host),m=s.monitor;
   const select=q=>host.querySelector(q);
   const live=s.status==='running';
   host.dataset.status=s.status;
   const heading=select('h2'),label=options.replay?'第 '+n+' 轮训练记录':stage(s);
   if(heading.textContent!==label)heading.textContent=label;
   const train=h?.models[m.arms.feedback.tag]?.train??options.train;
   const val=h?.models[m.arms.feedback.tag]?.n??options.val;
   const extra=s.step==='extra15',failed=s.status==='failed';
   const scope=extra?'扩展验证 15 张':'开发验证 '+val+' 张';
   select('.tm-heading p').textContent=[m.device.replace(/^NVIDIA GeForce /,'').replace(/ GPU$/,''),'每组 '+train+' 张训练票',scope].filter(Boolean).join(' · ');
   // 训练账本在开发验证完成时封存。后续复评只显示自封存以来的时间。
   const seconds=extra?Math.max(0,Date.now()/1000-m.last):m.elapsed;
   select('.tm-time span').textContent=extra?'扩展阶段用时':live?'已用时':failed?'中断前最后记录':'训练及开发验证';
   select('.tm-time b').textContent=failed?hour(m.last):duration(seconds);
   select('.tm-time small').textContent=live?'每 2 秒刷新':failed?'保留已完成的步骤':hour(m.started)+' – '+hour(m.last);
   // 在相邻两次服务端校时之间补一秒，断线时立即停住，不推算轮数和完成时间。
   clearTimeout(local.timer);
   if(live)local.timer=setTimeout(()=>{select('.tm-time b').textContent=duration(seconds+1)},1000);
   const groups=names.map(k=>arm(s,k)).join('');
   if(local.groups!==groups){select('.tm-arms').innerHTML=groups;local.groups=groups}
   select('.tm-result').innerHTML=bottom(s,h);
   const actions=select('.tm-bottom .buttons');
   const buttons=live?'<span>关闭页面后仍会继续训练</span>':options.commands||'';
   if(local.buttons!==buttons){actions.innerHTML=buttons;actions.hidden=!buttons;local.buttons=buttons}
   local.update(m,local.n!==n);
   local.n=n;
 }
 function offline(host){
   clearTimeout(cache.get(host)?.timer);
   const status=host.querySelector('.tm-time small');
   if(status)status.textContent='连接中断，正在重试';
 }
 return {render,offline};
})();
