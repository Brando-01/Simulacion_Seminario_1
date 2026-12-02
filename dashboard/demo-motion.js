"use strict";

// Draw each scene as a function of time so it can be paused, scrubbed and replayed.
const demoMotion = (() => {
  const teal = "#76ead8", sky = "#8bbcff", violet = "#bdadff", amber = "#fac183", coral = "#ff9b91";
  const paper = "#e8f2fa", soft = "#a7c0d2";
  const clamp = n => Math.max(0, Math.min(1, n));
  const mix = (a,b,t) => a + (b-a)*t;
  const ease = (p, start = 0, end = 1) => {
    const t = clamp((p-start)/(end-start));
    return t*t*(3-2*t);
  };
  const signed = value => Number(value).toFixed(2);
  const truncate = (value, length) => value.length > length ? value.slice(0,length-1)+"…" : value;

  function text(ctx, text, x, y, {color = paper, size = 17, align = "left", bold = false} = {}) {
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.font = (bold ? "600 " : "") + size + 'px "Segoe UI", sans-serif';
    ctx.fillText(text,x,y);
  }

  function rect(ctx,x,y,w,h,color,r=4) {
    ctx.beginPath(); ctx.roundRect(x,y,w,h,r); ctx.fillStyle=color; ctx.fill();
  }

  function dot(ctx, x, y, radius, color, glow = 0) {
    ctx.shadowColor = color;
    ctx.shadowBlur = glow;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(x,y,radius,0,2*Math.PI);
    ctx.fill();
    ctx.shadowBlur = 0;
  }

  function field(ctx,height,accent=teal) {
    const bg = ctx.createLinearGradient(0,0,1000,height);
    bg.addColorStop(0,"#0c1b28"); bg.addColorStop(.54,"#152d42"); bg.addColorStop(1,"#101b2c");
    rect(ctx,0,0,1000,height,bg,0);
    ctx.strokeStyle="#8cc1de10";
    ctx.lineWidth=1;
    ctx.beginPath();
    for(let x=28;x<1000;x+=28) {ctx.moveTo(x,0);ctx.lineTo(x,height);}
    for(let y=28;y<height;y+=28) {ctx.moveTo(0,y);ctx.lineTo(1000,y);}
    ctx.stroke();
    rect(ctx,27,19,27,3,accent,1);
  }

  function cable(ctx,a,b,color,width,alpha) {
    ctx.globalAlpha=alpha;
    ctx.strokeStyle=color; ctx.lineWidth=width;
    const dx=(b.x-a.x)*.52;
    ctx.beginPath();ctx.moveTo(a.x,a.y);
    ctx.bezierCurveTo(a.x+dx,a.y,b.x-dx,b.y,b.x,b.y);
    ctx.stroke();
    ctx.globalAlpha=1;
  }

  function pulse(ctx,a,b,t,color,size=3) {
    if(t<=0 || t>=1) return;
    // Same Bézier as the cable. A soft tail makes the direction readable.
    for(let i=5;i>=0;i--) {
      const q=Math.max(0,t-i*.026), u=1-q, dx=(b.x-a.x)*.52;
      const x=u**3*a.x+3*u*u*q*(a.x+dx)+3*u*q*q*(b.x-dx)+q**3*b.x;
      const y=mix(a.y,b.y,q*q*(3-2*q));
      ctx.globalAlpha=1-i*.16;
      dot(ctx,x,y,size*(1-i*.09),color,i===0?11:0);
    }
    ctx.globalAlpha=1;
  }

  function meter(ctx, values, x, y, width, gain, color=teal) {
    const scale=Math.max(.00001,...values.map(Math.abs));
    const cell=width/values.length;
    values.forEach((v,i) => {
      ctx.globalAlpha=.16+.79*Math.abs(v)/scale*gain;
      rect(ctx,x+i*cell,y,Math.max(2,cell-3),13,v<0?coral:color,2);
    });
    ctx.globalAlpha=1;
  }

  function autoencoder(ctx, t, p) {
    const scene=t.autoencoder_scene;
    field(ctx,440,violet);
    const stages=["Entrada ponderada","Encoder","Espacio latente","Decoder","Reconstrucción"];
    const xs=[192,360,500,640,783];
    const colors=[sky,sky,violet,teal,teal];
    const timings=[.02,.17,.31,.45,.59];
    const layers=scene.layers.map(({values},i) => values.map((value,j) => ({
      x:xs[i], y:215+(j-(values.length-1)/2)*(i===2?39:26), value
    })));
    text(ctx,"AUTOCODIFICADOR / PASE DE INFERENCIA",65,26,{color:soft,size:15,bold:true});
    text(ctx,"Muestra de neuronas",968,26,{color:soft,size:15,align:"right"});
    rect(ctx,447,66,106,268,"#c2a9ff13",9);
    const first=Math.max(.00001,...scene.weights.flat(2).map(Math.abs));
    scene.weights.forEach((matrix,i) => {
      matrix.forEach((row,dest) => row.forEach((w,src) => {
        const a=layers[i][src], b=layers[i+1][dest], magnitude=Math.abs(w)/first;
        const tone=w<0?coral:sky;
        const flow=ease(p,timings[i]+.04+(src%3)*.011,timings[i+1]+.13+(dest%4)*.013);
        cable(ctx,a,b,tone,.55+2.25*magnitude,.105+.31*magnitude*flow);
        if(magnitude>.31 && (src+dest)%3===0) pulse(ctx,a,b,flow,tone,1.5+1.8*magnitude);
      }));
    });
    layers.forEach((layer,i) => {
      const glow=ease(p,timings[i],timings[i]+.21);
      const peak=Math.max(.001,...layer.map(n=>Math.abs(n.value)));
      text(ctx,stages[i],xs[i],67,{size:i===0||i===4?16:17,align:"center",color:colors[i],bold:true});
      text(ctx,String(scene.layers[i].width)+" valores",xs[i],89,{size:14,align:"center",color:soft});
      layer.forEach((n,j) => {
        const strength=Math.abs(n.value)/peak;
        ctx.globalAlpha=.26+.74*glow;
        dot(ctx,n.x,n.y,4.2+3.3*strength*glow,n.value<0?coral:colors[i],3+10*strength*glow);
        if(i===0) {
          text(ctx,truncate(scene.features[j],18),n.x-15,n.y-3,{size:14,align:"right"});
          text(ctx,signed(n.value),n.x-15,n.y+11,{color:soft,size:12,align:"right"});
        } else if(i===4) {
          text(ctx,signed(n.value),n.x+15,n.y-2,{color:teal,size:15});
          text(ctx,"original "+signed(scene.original[j]),n.x+15,n.y+13,{color:soft,size:12});
        }
        ctx.globalAlpha=1;
      });
    });
    const comparison=ease(p,.74,.96);
    rect(ctx,30,348,940,62,"#0b1a28",7);
    text(ctx,"Reconstrucción frente a la entrada original",49,373,{size:16});
    text(ctx,"Promedio de los errores absolutos en todos los atributos",49,395,{color:soft,size:14});
    ctx.globalAlpha=.25+.75*comparison;
    text(ctx,"MAE  "+t.scores.autoencoder.toFixed(4),945,385,{color:amber,align:"right",size:23,bold:true});
    ctx.globalAlpha=1;
    text(ctx,"Enlaces: azul para pesos positivos, coral para negativos. El grosor representa la magnitud.",35,430,{color:soft,size:14});
  }

  function graph(ctx,g,p,t=null) {
    const message=Boolean(t);
    const height=message?440:340;
    const target={x:message?660:863,y:message?175:155};
    field(ctx,height,sky);
    text(ctx,message?"GRAPHSAGE / AGREGACIÓN POR CAPAS":"GRAFO TEMPORAL / VECINOS ENTRANTES",65,26,{color:soft,size:15,bold:true});
    const edges=message?g.message_edges:g.edges;
    const directIds=g.nodes.filter(n=>n.id!==g.target).map(n=>n.id)
      .filter(id=>edges.some(([a,b])=>a===id && b===g.target));
    const secondIds=[...new Set(edges.filter(([,b])=>b!==g.target).map(([a])=>a))].filter(id=>!directIds.includes(id));
    const positions=new Map([[g.target,target]]);
    directIds.forEach((id,i) => positions.set(id,{
      x:message?382:138+i*560/Math.max(1,directIds.length-1),
      y:message?72+i*208/Math.max(1,directIds.length-1):[93,204,148][i%3],
    }));
    secondIds.forEach((id,i) => positions.set(id,{x:105+(i%2)*82,y:59+i*236/Math.max(1,secondIds.length-1)}));
    edges.forEach(([a,b],i) => {
      const from=positions.get(a),to=positions.get(b);
      if(!from || !to) return;
      const start=(message?(b===g.target?.38:.10):.28)+(i%5)*.024;
      const flow=ease(p,start,start+.33);
      cable(ctx,from,to,b===g.target?sky:violet,1.1+flow*1.5,.16+flow*.49);
      pulse(ctx,from,to,flow,b===g.target?teal:violet,3.4);
    });
    positions.forEach(({x,y},id) => {
      const isTarget=id===g.target;
      const i=directIds.indexOf(id);
      const level=isTarget?2:i>=0?1:0;
      const reveal=message?ease(p,level*.12,.28+level*.18):isTarget?ease(p,.22,.53):ease(p,i*.026,i*.026+.27);
      const color=isTarget?teal:level===1?sky:violet;
      ctx.globalAlpha=.16+.84*reveal;
      dot(ctx,x,y,isTarget?14:7,color,5+12*reveal);
      if(isTarget||level===1) text(ctx,"T"+id,x,y+31,{align:"center",size:isTarget?18:13,color:isTarget?teal:soft,bold:isTarget});
      if(!message && !isTarget) {
        const age=g.nodes.find(n=>n.id===id).seconds_ago/3600;
        text(ctx,age.toFixed(1)+" h antes",x,y+47,{align:"center",size:12,color:soft});
      }
      ctx.globalAlpha=1;
    });
    if(!message) {
      text(ctx,"Historial observado",48,303,{color:soft,size:16});
      text(ctx,"Transacción objetivo",target.x,303,{align:"center",size:16,color:teal});
      return;
    }
    const gain=ease(p,.65,.89);
    const output={x:795,y:175};
    cable(ctx,{x:682,y:175},output,teal,2,.2+gain*.55);
    pulse(ctx,{x:682,y:175},output,gain,teal,3.4);
    rect(ctx,795,146,169,58,"#193a4c",8);
    text(ctx,"Puntaje",879,168,{align:"center",size:15,color:soft});
    text(ctx,t.scores.gnn.toFixed(4),879,190,{align:"center",color:teal,bold:true,size:19});
    const vectors=[
      ["Promedio de vecinos",t.mean,sky,.16],
      ["Activación de capa 1",t.gnn_first,violet,.36],
      ["Embedding de capa 2",t.gnn,teal,.58]
    ];
    vectors.forEach(([name,values,color,start],i) => {
      const x=34+i*316;
      rect(ctx,x,335,283,69,"#0b1a28",7);
      text(ctx,name,x+13,358,{size:16,color:soft});
      meter(ctx,values,x+13,373,253,ease(p,start,start+.26),color);
    });
    text(ctx,"Las barras muestran componentes reales del vector del nodo objetivo.",37,427,{size:14,color:soft});
  }

  function hybrid(ctx,t,p) {
    field(ctx,400,teal);
    text(ctx,"MODELO HÍBRIDO / FUSIÓN DE REPRESENTACIONES",65,26,{color:soft,size:15,bold:true});
    const components=[
      ["Autoencoder · latente",t.branch_vectors[0],teal],
      ["GraphSAGE · embedding",t.branch_vectors[1],sky],
      ["Proyección tabular",t.branch_vectors[2],violet],
      ["Error de reconstrucción",[t.hybrid_mae],amber]
    ];
    const join={x:504,y:193}, output={x:804,y:193};
    components.forEach(([name,values,color],i) => {
      const y=55+i*73, start={x:344,y:y+29};
      const load=ease(p,.03+i*.085,.49+i*.085);
      cable(ctx,start,join,color,1.9,.22+load*.52);
      pulse(ctx,start,join,load,color,3.6);
      rect(ctx,34,y,310,59,"#1c3c50",8);
      text(ctx,name,49,y+22,{size:16,color});
      text(ctx,String(t.fusion[i]),323,y+22,{size:15,color:soft,align:"right"});
      meter(ctx,values,49,y+33,i===3?105:263,load,color);
    });
    const classify=ease(p,.62,.91);
    cable(ctx,{x:724,y:193},output,teal,2.4,.17+classify*.58);
    pulse(ctx,{x:724,y:193},output,classify,teal,4.5);
    rect(ctx,504,145,220,96,"#203e55",8);
    text(ctx,"Concatenación",614,178,{align:"center",bold:true,size:21});
    text(ctx,t.fusion.join(" + ")+" = "+t.fusion.reduce((a,b)=>a+b,0),614,205,{align:"center",color:soft,size:17});
    rect(ctx,804,145,164,96,"#244e5b",8);
    text(ctx,"Puntaje",886,178,{align:"center",size:18,bold:true});
    ctx.globalAlpha=classify;
    text(ctx,t.scores.hybrid.toFixed(4),886,210,{align:"center",color:teal,bold:true,size:27});
    ctx.globalAlpha=1;
    text(ctx,"LayerNorm, MLP y sigmoide",736,272,{align:"center",color:soft,size:15});
    text(ctx,"Cada rama aporta su propio vector al clasificador.",503,372,{align:"center",color:soft,size:16});
  }

  return {autoencoder, graph, hybrid, ease, field};
})();
