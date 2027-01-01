"use strict";
const $ = s => document.querySelector(s);
const names = ["Rastrigin","Ackley","Sphere","Easom","McCormick"];
const colors = ["#008671","#5964d6","#de761a","#ad4797","#168bc1","#976038"];
const darkColors=["#42ddba","#9caaff","#ffac5c","#ee86cf","#58ccff","#d3ad8b"];
const dark=()=>document.documentElement.classList.contains("dark");
const color = i => (dark()?darkColors:colors)[i] || "hsl("+i*137.5+" 65% 40%)";
const fmt = x => x == null ? "—" : x.toLocaleString("pt-BR", Math.abs(x)>0 && (Math.abs(x)<.0001 || Math.abs(x)>=1e6)
    ? {notation:"scientific",maximumFractionDigits:4} : {maximumSignificantDigits:6,useGrouping:false});
const requests = body => ({method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
let session, config, results, selected, completed, running=false, pointer=null, frame=0, example=false;
const canvas=$("#plot"), ctx=canvas.getContext("2d");

function spark(index){
    const samples=Array.from({length:121},(_,i)=>{
        const x=(i-60)/60;
        return [x*x-.42*Math.cos(18*x),Math.sqrt(Math.abs(x))-.14*Math.cos(19*x),
                x*x,-Math.exp(-70*(x-.24)**2),Math.sin(5*x)+x][index];
    });
    const lo=Math.min(...samples), hi=Math.max(...samples);
    return samples.map((v,i)=>[i/2,21-19*(v-lo)/(hi-lo)].join(",")).join(" ");
}
$("#choices").innerHTML=names.map((name,i)=>`<label class="choice"><input type="checkbox" value="${name}" ${i===0?"checked":""}>${name}<svg viewBox="0 0 60 24" aria-hidden="true"><polyline points="${spark(i)}"/></svg></label>`).join("");
function variable(){
    $("#endLabel").hidden=$("#final").disabled=!$("#variable").checked;
    $("#rate").firstChild.nodeValue=$("#variable").checked?"Taxa inicial (%)":"Mutação (%)";
}
$("#variable").onchange=variable;
$("#settings").onreset=()=>requestAnimationFrame(variable);
variable();

function parameters(){
    const functions=Array.from(document.querySelectorAll("#choices :checked"),el=>el.value);
    return {functions, paused:$("#pausedStart").checked, workers:Number($("#workers").value), pace: Number($("#pace").value), population:$("#population").valueAsNumber,generations:$("#generations").valueAsNumber,
        tests:$("#tests").valueAsNumber,dimensions:$("#dimensions").valueAsNumber,
        mutation:$("#mutation").valueAsNumber,final:$("#variable").checked?$("#final").valueAsNumber:null};
}
function status(text,off=false){
    $("#status").textContent=text;
    $("#status").classList.toggle("off",off);
}
function initialize(data, demo){
    config=data;
    example=demo;
    results=Object.fromEntries(config.functions.map(name=>[name,[]]));
    completed=0;
    selected=config.functions[0];
    landscape.reset(config,results);
    $("#tabs").replaceChildren();
    paused=false;busy=data.paused;parallelism=1;
    for(const name of config.functions){
        const tab=document.createElement("button");
        tab.textContent=name;
        tab.onclick=()=>{selected=name;landscape.choose(name);render()};
        $("#tabs").append(tab);
    }
    $("progress").hidden=false;
    $("progress").max=config.functions.length*config.tests*config.generations;
    status("Executando");
    render();
}

async function execute(demo=false){
    if(running || cpu.busy()) return;
    const data=parameters();
    const previous=$("#status").textContent;
    $("#error").textContent="";
    if(!data.functions.length){$("#error").textContent="Selecione pelo menos uma função.";return}
    session=null;
    running=true;
    status("Preparando…");
    $("#start").hidden=$("#controls").disabled=$("#reset").disabled=$("#export").disabled=true;
    let started=false;
    try{
        const response=await fetch("/run",requests(data));
        if(!response.ok) throw Error(await response.text());
        session=await response.text();
        started=true;
        initialize(data,demo);
        $("#execution").hidden=false;
        updateControls();
        // Short responses avoid network buffering during rapid generations.
        while(true){
            const next=await fetch("/next",requests(session));
            if(!next.ok) throw Error(await next.text());
            const event=await next.json();
            if(event.error) throw Error(event.error);
            if(event.status){
                status(event.status,event.status!=="Concluído");
                break;
            }
            if(event.state){
                paused=event.state==="paused";
                busy=false;
                selected=landscape.sync()||selected;
                status(paused?"Pausado":"Executando");
                updateControls();
                render();
                continue;
            }
            if(!event.name) continue;
            parallelism=event.workers;
            if(event.lead) activeTrial=event.trial;
            trialName=event.name;
            const trial=results[event.name][event.trial]??={history:[]};
            if(landscape.receive(event, trial)) selected=event.name;
            trial.history.push(...event.values);
            trial.fitness=event.fitness;
            trial.genes=event.genes;
            trial.seconds=event.seconds;
            trial.done=event.done;
            completed+=event.values.length;
            updateControls();
            status(event.name+" · "+Math.floor(100*completed/$("progress").max)+"%");
            if(!frame) frame=requestAnimationFrame(render);
        }
    }catch(error){
        $("#error").textContent=error.message==="Failed to fetch"?"Conexão perdida. Confira o servidor local.":error.message;
        if(started || !config) status("Erro",true);
        else status(previous,previous==="Interrompido");
    }finally{
        running=false;
        $("#controls").disabled=$("#reset").disabled=$("#start").hidden=$("#stop").disabled=false;
        $("#execution").hidden=$("progress").hidden=true;
        paused=busy=false;activeTrial=0;trialName="";
        $("#export").disabled=!completed;
        if(config) render();
    }
}
$("#settings").onsubmit=e=>{e.preventDefault();execute()};
let paused=false, busy=false, parallelism=1, activeTrial=0, trialName="";
function updateControls(){
    const n=Math.min(parallelism,config.tests-activeTrial);
    const first=activeTrial+1;
    const label=n===1?"Teste "+first:"Testes "+first+"–"+(first+n-1);
    $("#runState").textContent=(busy?"Aguarde":paused?"Pausado":"Em execução")+" · "+(trialName||selected)+" · "+label;
    $("#execution").classList.toggle("paused",paused);
    $("#pause").textContent=paused?"Retomar":"Pausar";
    $("#pause").disabled=busy;
    $("#step").disabled=!paused||busy;
    $("#step").title=n===1?"Avançar uma geração":"Avançar uma geração em cada teste ativo";
}

async function command(action){
    if(!running || (busy && action!=="stop")) return;
    const token=session;
    busy=true;
    updateControls();
    try{
        const reply=await fetch("/"+action,requests(token));
        if(!reply.ok) throw Error();
    }catch{
        if(!running || token!==session) return;
        busy=false;
        updateControls();
        $("#error").textContent="Falha ao controlar a execução. Confira a conexão.";
    }
}
$("#pause").onclick=()=>command(paused?"resume":"pause");
$("#step").onclick=()=>command("step");
$("#stop").onclick=()=>command("stop");
window.addEventListener("pagehide",()=>{
    if(running && session) fetch("/stop",{...requests(session),keepalive:true}).catch(()=>{});
});


function render(){
    frame=0;
    if(!config) return;
    $("progress").value=completed;
    const rate=config.mutation+"%"+(config.final===null?"":" → "+config.final+"%");
    $("#summary").textContent=(example?"Exemplo inicial  ·  ":"")+"População "+config.population+"  ·  "+config.generations+" gerações  ·  "+config.dimensions+"D  ·  Mutação "+rate+"  ·  CPU "+parallelism+(parallelism===1?" tarefa":" tarefas");
    for(const tab of $("#tabs").children) tab.setAttribute("aria-selected",tab.textContent===selected);
    const list=results[selected], values=list.filter(t=>t.done).map(t=>t.history.at(-1));
    const n=values.length,mean=values.reduce((a,b)=>a+b,0)/n;
    const std=Math.sqrt(values.reduce((a,b)=>a+(b-mean)**2,0)/n);
    const stats=[Math.min(...values),mean,std,Math.max(...values)];
    $("#metrics").innerHTML=["Melhor fitness","Média","Desvio padrão","Pior fitness"].map((label,i)=>
        `<div class="metric">${label}<strong title="${n?stats[i]:"Aguardando teste concluído"}">${n?fmt(stats[i]):"—"}</strong></div>`).join("");
    $("#count").textContent=n+" de "+config.tests+" concluídos";
    const dot=i=>`<span class="dot" data-index="${i}"></span>`;
    $("#legend").innerHTML=list.map((_,i)=>`<span class="tag">${dot(i)}Teste ${i+1}</span>`).join("");
    $("tbody").innerHTML=list.map((t,i)=>`<tr><td>${dot(i)}${i+1}${t.done?"":running?(paused?" · Pausado":" · Rodando"):" · Parcial"}</td><td>${t.history.length}</td><td title="${t.fitness}">${fmt(t.fitness)}</td><td title="${t.genes.join(", ")}">${t.genes.map(fmt).join(" ; ")}</td><td>${t.seconds.toFixed(3).replace(".",",")} s</td></tr>`).join("")||'<tr><td colspan="5">Aguardando execução…</td></tr>';
    document.querySelectorAll(".dot").forEach(el=>el.style.background=color(+el.dataset.index));
    landscape.refresh(running);
    draw();
}

// Symmetric log keeps negative fitness and zero visible.
function draw(){
    if(!config) return;
    const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio;
    canvas.width=w*dpr;canvas.height=h*dpr;
    ctx.scale(dpr,dpr);
    const list=results[selected].filter(t=>t.history.length),tip=$("#tip");
    tip.hidden=true;
    ctx.font="12px Segoe UI, sans-serif";
    ctx.fillStyle=dark()?"#b6cedf":"#607781";
    if(!list.length){ctx.textAlign="center";ctx.fillText("Aguardando dados…",w/2,h/2);return}
    const log=$("#scale").value==="log";
    const transform=x=>log?Math.sign(x)*Math.log10(1+Math.abs(x)*1e8):x;
    const inverse=y=>log?Math.sign(y)*(10**Math.abs(y)-1)/1e8:y;
    let lo=Infinity,hi=-Infinity;
    for(const t of list){
        lo=Math.min(lo,transform(t.history.at(-1)));
        hi=Math.max(hi,transform(t.history[0]));
    }
    if(hi===lo){const pad=Math.abs(lo)*.05||1;hi+=pad;lo-=pad}
    const left=73,right=w-18,top=15,bottom=h-25,total=config.generations;
    const X=i=>total===1?(left+right)/2:left+i*(right-left)/(total-1);
    const Y=v=>bottom-(transform(v)-lo)*(bottom-top)/(hi-lo);
    function line(x,y,a,b){
        ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(a,b);ctx.stroke();
    }
    ctx.strokeStyle=dark()?"#30485a":"#e2eaed";ctx.textAlign="right";ctx.textBaseline="middle";
    for(let j=0;j<=4;j++){
        const y=bottom-(bottom-top)*j/4;
        line(left,y,right,y);
        const tick=inverse(lo+(hi-lo)*j/4);
        ctx.fillText(fmt(Number(tick.toPrecision(4))),left-10,y,left-12);
    }
    ctx.textAlign="center";
    const ticks=Math.min(total-1,Math.max(2,Math.floor((right-left)/85)));
    for(let i=0;i<=ticks;i++){
        const g=Math.round((total-1)*i/(ticks||1));
        ctx.fillText(g+1,X(g),bottom+16);
    }
    const index=pointer==null?null:Math.round(Math.max(0,Math.min(1,(pointer-left)/(right-left)))*(total-1));
    if(index!=null){
        ctx.strokeStyle="#8ea2ac";ctx.setLineDash([3,3]);
        line(X(index),top,X(index),bottom);ctx.setLineDash([]);
    }
    const labels=["Geração "+(index+1)];
    list.forEach((t,i)=>{
        ctx.strokeStyle=ctx.fillStyle=color(i);
        ctx.lineWidth=2;ctx.lineJoin="round";ctx.beginPath();
        t.history.forEach((v,k)=>{
            if(k)ctx.lineTo(X(k),Y(t.history[k-1]));
            ctx.lineTo(X(k),Y(v));
        });
        ctx.stroke();
        const k=index??t.history.length-1;
        if(k<t.history.length){
            ctx.beginPath();ctx.arc(X(k),Y(t.history[k]),3,0,Math.PI*2);ctx.fill();
            labels.push("Teste "+(i+1)+"   "+fmt(t.history[k]));
        }
    });
    if(index!=null && labels.length>1){
        tip.textContent=labels.join("\n");tip.hidden=false;
        tip.style.left=Math.max(0,Math.min(w-tip.offsetWidth,X(index)+(X(index)>w*.6?-tip.offsetWidth-10:10)))+"px";
    }
}
canvas.onpointermove=e=>{pointer=e.offsetX;draw()};
canvas.onpointerleave=()=>{pointer=null;draw()};
$("#scale").onchange=draw;
new ResizeObserver(draw).observe(canvas);

$("#export").onclick=()=>{
    const rows=[["Função","Teste","Geração","Melhor fitness","Estado do teste","População","Dimensões","Mutação inicial (%)","Mutação final (%)","Tempo do teste (s)","Coordenadas finais do teste"]];
    for(const [name,trials] of Object.entries(results)){
        trials.forEach((t,i)=>t.history.forEach((value,k)=>{
            const last=k===t.history.length-1;
            rows.push([name,i+1,k+1,value,t.done?"Concluído":"Parcial",config.population,config.dimensions,
                config.mutation,config.final,last?t.seconds:"",last?t.genes.join(" | "):""]);
        }));
    }
    const csv=rows.map(row=>row.map(x=>typeof x==="number"?String(x).replace(".",","):x).join(";")).join("\r\n");
    const link=document.createElement("a");
    link.href=URL.createObjectURL(new Blob(["\uFEFF",csv],{type:"text/csv;charset=utf-8"}));
    link.download="proteus-"+Date.now()+".csv";link.click();
    setTimeout(()=>URL.revokeObjectURL(link.href),5000);
};

const landscape = createLandscape(names, fmt);
$("#choices").onchange=e=>{
    const name=e.target.checked?e.target.value:$("#choices :checked")?.value;
    if(name) landscape.preview(name,Number($("#dimensions").value));
};
$("#dimensions").onchange=()=>landscape.preview($("#choices :checked")?.value||selected,Number($("#dimensions").value));
$("#settings").addEventListener("reset",()=>requestAnimationFrame(()=>landscape.preview("Rastrigin",2)));
function theme(enabled){
    document.documentElement.classList.toggle("dark",enabled);
    $("#theme").setAttribute("aria-pressed",String(enabled));
    $("#theme").title=enabled?"Ativar tema claro":"Ativar tema escuro";
    landscape.invalidate();
    if(config) render();
}
const saved=document.cookie.split("; ").find(c=>c.startsWith("proteus_theme="));
theme(saved?saved==="proteus_theme=dark":matchMedia("(prefers-color-scheme: dark)").matches);
$("#theme").onclick=()=>{
    theme(!dark());
    document.cookie="proteus_theme="+(dark()?"dark":"light")+"; Max-Age=31536000; Path=/; SameSite=Strict";
};
fetch("/capacity").then(r=>r.json()).then(limit=>{
    for(let n=2;n<=limit;n++) $("#workers").add(new Option(n+" tarefas",n));
}).catch(()=>{ /* Automatic selection remains available. */ });
const cpu=cpuPanel();
cpu.start().then(()=>execute(true));
