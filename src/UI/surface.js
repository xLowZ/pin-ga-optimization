"use strict";

// The plotted slice fixes the remaining coordinates at zero. Trial fitness
// always comes directly from Python, including for higher dimensions.
function sliceValue(name, x, y, dimensions) {
    const {cos, sin, PI, exp, sqrt, E} = Math;
    const r = x*x + y*y;
    const c = cos(2*PI*x) + cos(2*PI*y);
    switch(name) {
        case "Sphere": return r;
        case "Rastrigin": return r + 20 - 10*c;
        case "Ackley": return 20 + E - 20*exp(-.2*sqrt(r/dimensions)) - exp((c + dimensions - 2)/dimensions);
        case "Easom": return -cos(x)*cos(y)*exp(-((x-PI)**2+(y-PI)**2));
        case "McCormick": return sin(x+y)+(x-y)**2-1.5*x+2.5*y+1;
    }
}

function makeMesh(name, dimensions, detail) {
    const domains = {Rastrigin:[-5.12,5.12], Sphere:[-1000,1000], Ackley:[-5,5],
        Easom:detail?[Math.PI-3,Math.PI+3]:[-100,100], McCormick:[-1.5,4]};
    const xlim = domains[name], ylim = name==="McCormick"?[-3,4]:xlim;
    const unit = (v,lim)=>2*(v-lim[0])/(lim[1]-lim[0])-1;
    function axis(lim) {
        const n = dimensions===1 ? 600 : 144;
        const values=Array.from({length:n+1},(_,i)=>lim[0]+(lim[1]-lim[0])*i/n);
        // Sample the narrow Easom well even when the full domain is visible.
        if(name==="Easom" && !detail){
            for(let i=-32;i<=32;i++) values.push(Math.PI+i/8);
            values.sort((a,b)=>a-b);
        }
        return values;
    }
    const xs=axis(xlim), ys=dimensions===1?[0]:axis(ylim);
    let min=Infinity,max=-Infinity;
    const points=[];
    for(const y of ys) for(const x of xs) {
        const z=sliceValue(name,x,y,dimensions);
        min=Math.min(min,z);max=Math.max(max,z);
        points.push({x:unit(x,xlim), y:unit(y,ylim), z});
    }
    const height=v=>(v-min)/(max-min);
    const palette=[[67,65,143],[35,131,185],[24,184,178],[138,221,155],[255,223,112]];
    const cols=xs.length;
    points.forEach((p,i)=>{
        const h=p.z=height(p.z);
        const j=Math.min(3,Math.floor(4*h)), t=4*h-j;
        // Finite differences in plot space for a fixed directional light.
        const l=i%cols?points[i-1]:p, r=i%cols<cols-1?points[i+1]:p;
        const b=points[i-cols]||p, f=points[i+cols]||p;
        p.neighbors=[l,r,b,f];
        p.rgb=palette[j].map((v,k)=>v+(palette[j+1][k]-v)*t);
    });
    for(const p of points) {
        const [l,r,b,f]=p.neighbors;
        const a=(r.z-l.z)/(r.x-l.x), d=(f.z-b.z)/(f.y-b.y||1);
        const shade=.79+.34*(.45*a-.3*d+.84)/Math.hypot(a,d,1);
        p.rgb=p.rgb.map(v=>v*shade);
        delete p.neighbors;
    }
    return {points,cols,min,max,xlim,ylim,height,unit};
}

// Orthographic projection with a depth buffer. Cache the static surface
// between camera moves so population updates only redraw the markers.
function renderMesh(layer, mesh, camera, width, height, ratio, flat) {
    const g=layer.getContext("2d");
    const W=layer.width=Math.round(width*ratio), H=layer.height=Math.round(height*ratio);
    const c=Math.cos(camera.yaw), s=Math.sin(camera.yaw);
    const a=Math.sin(camera.pitch), b=Math.cos(camera.pitch);
    const {cols,points}=mesh;
    function project(x,y,z) {
        if(flat) return [x,-z,0];
        const q=s*x+c*y;
        return [c*x-s*y, -a*q-b*z*.78, -b*q+a*z*.78];
    }
    let top=Infinity,bottom=-Infinity;
    for(const p of points) {
        const [,v]=project(p.x,p.y,p.z);
        top=Math.min(top,v);bottom=Math.max(bottom,v);
    }
    const span=flat?1:Math.abs(c)+Math.abs(s);
    bottom=Math.max(bottom,flat?0:a*span);
    const scale=camera.zoom*Math.min((width-90)/(2*span),(height-60)/(bottom-top));
    function screen(x,y,z) {
        const [u,v,depth]=project(x,y,z);
        return [width/2+camera.dx+scale*u, height/2-6+camera.dy+scale*(v-(top+bottom)/2),depth];
    }
    g.scale(ratio,ratio);
    const dark=document.documentElement.classList.contains("dark");
    g.strokeStyle=dark?"#375269":"#c4d6dc";g.fillStyle=dark?"#b6cedf":"#496573";g.font="12px Segoe UI, sans-serif";
    g.textAlign="center";g.textBaseline="middle";
    const label=v=>Number(v.toFixed(2)).toLocaleString("pt-BR");
    if(flat){
        for(let i=0;i<=4;i++){
            const [left,y]=screen(-1,0,i/4);
            g.beginPath();g.moveTo(left,y);g.lineTo(screen(1,0,0)[0],y);g.stroke();
        }
        g.beginPath();
        for(const p of points) {
            const [x,y]=screen(p.x,0,p.z);g.lineTo(x,y);
        }
        g.lineWidth=2.5;g.strokeStyle="#008675";g.stroke();
    }else{
        for(let i=0;i<=10;i++){
            const k=i/5-1;
            g.beginPath();
            g.moveTo(...screen(k,-1,0));g.lineTo(...screen(k,1,0));
            g.moveTo(...screen(-1,k,0));g.lineTo(...screen(1,k,0));g.stroke();
        }
        const img=g.getImageData(0,0,W,H), pixels=img.data;
        const depth=new Float32Array(W*H).fill(-Infinity);
        for(const p of points){
            const [x,y,z]=screen(p.x,p.y,p.z);
            p.u=x*ratio;p.v=y*ratio;p.depth=z;
        }
        // Barycentric interpolation of depth, color and subtle contour lines.
        function triangle(p,q,r) {
            const dx=q.u-p.u, dy=q.v-p.v, ex=r.u-p.u, ey=r.v-p.v;
            const det=dx*ey-dy*ex;
            if(Math.abs(det)<1e-8) return;
            const x0=Math.max(0,Math.ceil(Math.min(p.u,q.u,r.u)));
            const x1=Math.min(W-1,Math.floor(Math.max(p.u,q.u,r.u)));
            const y0=Math.max(0,Math.ceil(Math.min(p.v,q.v,r.v)));
            const y1=Math.min(H-1,Math.floor(Math.max(p.v,q.v,r.v)));
            for(let y=y0;y<=y1;y++) for(let x=x0;x<=x1;x++){
                const v=((x-p.u)*ey-(y-p.v)*ex)/det;
                const w=((y-p.v)*dx-(x-p.u)*dy)/det, u=1-v-w;
                if(u< -1e-6 || v< -1e-6 || w< -1e-6) continue;
                const i=y*W+x, z=p.depth*u+q.depth*v+r.depth*w;
                if(z<depth[i]) continue;
                depth[i]=z;
                const level=14*(p.z*u+q.z*v+r.z*w);
                const shade=Math.abs(level-Math.round(level)) < .035 ? .89 : 1;
                for(let k=0;k<3;k++) pixels[4*i+k]=(p.rgb[k]*u+q.rgb[k]*v+r.rgb[k]*w)*shade;
                pixels[4*i+3]=255;
            }
        }
        for(let i=cols+1;i<points.length;i++){
            if(i%cols===0) continue;
            triangle(points[i-cols-1],points[i-cols],points[i]);
            triangle(points[i-cols-1],points[i-1],points[i]);
        }
        g.putImageData(img,0,0);
    }
    function ticks(axis,lim){
        const sign=axis==="x"?(c>=0?-1:1):(s>=0?-1:1);
        for(let j=0;j<=4;j++){
            const k=j/2-1;
            const [x,y]=axis==="x"?screen(k,flat?0:sign,0):screen(sign,k,0);
            const text=j===2?axis:label(lim[0]+(lim[1]-lim[0])*j/4);
            if(width<500 && j%2) continue;
            const offset=flat?0:Math.sign((axis==="x"?-s:c)*sign)*27;
            g.fillText(text,x+offset,y+15+(j===2?3:0));
        }
    }
    ticks("x",mesh.xlim);
    if(!flat) ticks("y",mesh.ylim);
    return screen;
}

function createLandscape(names, fmt) {
    const el=id=>document.getElementById(id);
    const canvas=el("surface"), g=canvas.getContext("2d");
    const layer=document.createElement("canvas");
    const functions=el("function3d"), trials=el("trial3d"), seek=el("seek");
    const probe=el("probe"), play=el("play");
    let data, results, active, name, dim=2, trial=0, index=0;
    let camera, mesh, project, drag, timer, queued, displayed, markers=[];
    let follow=true, tail=true, detail=false, running=false;
    for(const entry of names) functions.add(new Option(entry,entry));

    const current=()=>dim===data?.dimensions?results?.[name]?.[trial]:undefined;
    const frames=()=>current()?.frames||[];
    function pause() {
        clearInterval(timer);timer=null;
        play.textContent="▶";play.title="Reproduzir gerações";
        play.setAttribute("aria-label",play.title);
    }
    function home(){
        camera={yaw:.61,pitch:.46,zoom:1,dx:0,dy:0};
        invalidate();
    }
    function invalidate(){
        project=null;
        if(!queued) queued=requestAnimationFrame(()=>{queued=null;paint()});
    }
    function switchView(next,dimension,number){
        pause();
        if(name!==next || dim!==dimension){
            name=next;dim=dimension;mesh=null;detail=false;
            home();
        }
        trial=number;
        functions.value=name;
        tail=true;
        index=0;
        displayed=null;
    }
    function choose(next) {
        follow=false;
        switchView(next,data.dimensions,Math.max(0,(results[next]?.length||0)-1));
        refresh(running);
    }
    function preview(next,d) {
        if(!next || !data) return;
        const dimension=["Easom","McCormick"].includes(next)?2:
            Math.max(next==="Ackley"?2:1,Math.min(100,Math.trunc(d)||2));
        if(dimension===data.dimensions && data.functions.includes(next)){
            document.querySelectorAll("#tabs button")[data.functions.indexOf(next)].click();
        }else{
            follow=false;
            switchView(next,dimension,0);
            refresh(running);
        }
    }
    function reset(config,storage){
        data=config;results=storage;active=null;follow=true;
        switchView(config.functions[0],config.dimensions,0);
    }
    function receive(event,t) {
        if(event.lead) active=event;
        t.frames??=[];
        t.stride=event.stride;
        if(t.frames.length && !t.frames.at(-1).retain) t.frames.pop();
        for(const item of event.frames){
            // NumPy sends interleaved little-endian doubles, without decimal rounding.
            const bytes=Uint8Array.fromBase64 ? Uint8Array.fromBase64(item.points)
                : Uint8Array.from(atob(item.points),ch=>ch.charCodeAt(0));
            const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
            item.points=new Float64Array(bytes.length/8);
            for(let i=0;i<item.points.length;i++) item.points[i]=view.getFloat64(i*8,true);
            t.frames.push(item);
        }
        if(follow && event.lead && (name!==event.name || trial!==event.trial))
            switchView(event.name,data.dimensions,event.trial);
        return follow;
    }
    function refresh(busy) {
        running=busy;
        const count=dim===data.dimensions?(results[name]?.length||0):0;
        if(trials.length!==count){
            trials.replaceChildren();
            for(let i=0;i<count;i++) trials.add(new Option("Teste "+(i+1),i));
        }
        trials.hidden=!count;
        trials.value=trial;
        const sequence=frames();
        seek.max=Math.max(0,sequence.length-1);
        if(tail) index=Number(seek.max);
        index=Math.min(index,Number(seek.max));
        seek.value=index;
        el("live").hidden=!running||follow;
        el("timeline").hidden=!sequence.length&&!running;
        play.disabled=seek.disabled=sequence.length<2;
        const snapshot=sequence[index];
        el("generation").textContent=snapshot?"Geração "+snapshot.generation+" / "+data.generations:"Aguardando";
        el("viewName").textContent=dim===1?"1D":"3D";
        el("focus").hidden=name!=="Easom";
        el("instruction").textContent=dim===1?"Arraste para mover":"Arraste para girar · Shift + arraste para mover";
        const notes=[];
        if(!sequence.length) notes.push("Prévia de "+name+" · "+dim+"D. Sem população para exibir.");
        if(dim>2) notes.push("Projeção em x e y com as demais variáveis em zero. Os pontos indicam o fitness real ao passar o mouse.");
        if(detail) notes.push("Recorte de Easom em π ± 3. Pontos fora da região ficam ocultos.");
        if(current()?.stride>1) notes.push("Histórico 3D amostrado a cada "+current().stride+" gerações.");
        el("note").textContent=notes.join(" ");
        el("surfaceKey").firstElementChild.textContent=dim>2?"Projeção":"Fitness";
        if(displayed!==snapshot || !project) paint();
    }
    function paint(){
        const w=canvas.clientWidth,h=canvas.clientHeight;
        if(!name||w<100||h<50) return;
        const ratio=drag?1:Math.min(2,Math.max(1.5,devicePixelRatio));
        if(!mesh) {
            mesh=makeMesh(name,dim,detail);
            el("high").textContent=fmt(Number(mesh.max.toPrecision(4)));
            el("low").textContent=fmt(Number(mesh.min.toPrecision(4)));
        }
        if(!project){
            project=renderMesh(layer,mesh,camera,w,h,ratio,dim===1);
            canvas.width=layer.width;canvas.height=layer.height;
            g.scale(ratio,ratio);
        }
        g.clearRect(0,0,w,h);
        g.drawImage(layer,0,0,w,h);
        probe.hidden=true;
        markers=[];
        displayed=frames()[index];
        const values=displayed?.points;
        let best=-1;
        for(let i=0;i<values?.length;i+=3){
            const x=values[i],y=values[i+1],f=values[i+2];
            if(best===-1 || f<values[best+2]) best=i;
            const u=mesh.unit(x,mesh.xlim),v=mesh.unit(y,mesh.ylim);
            if(detail && (Math.abs(u)>1 || Math.abs(v)>1)) continue;
            const z=dim>2?sliceValue(name,x,y,dim):f;
            const [px,py,depth]=project(u,v,mesh.height(z));
            markers.push({px,py,x,y,f,z,depth,i});
        }
        // Draw markers above the terrain, including those in deep valleys.
        markers.sort((p,q)=>p.depth-q.depth);
        const radius=markers.length>500?2.3:3.9;
        g.lineWidth=1.2;
        g.strokeStyle="white";g.fillStyle="#ee3058";
        for(const m of markers) {
            g.beginPath();g.arc(m.px,m.py,radius,0,2*Math.PI);g.fill();g.stroke();
        }
        const winner=markers.find(m=>m.i===best);
        if(winner){
            g.save();g.translate(winner.px,winner.py);g.rotate(Math.PI/4);
            g.fillStyle="#ffda3e";g.strokeStyle="#172835";g.lineWidth=2;
            g.fillRect(-5.5,-5.5,11,11);g.strokeRect(-5.5,-5.5,11,11);g.restore();
        }
        el("members").textContent=markers.length+" indivíduos";
        el("best3d").textContent=best<0?"Melhor indivíduo":
            "Melhor: "+fmt(values[best+2])+(!winner?" (fora do recorte)":"");
    }
    function inspect(e){
        let closest=null,dist=12;
        for(const m of markers){
            const d=Math.hypot(m.px-e.offsetX,m.py-e.offsetY);
            if(d<dist){closest=m;dist=d}
        }
        probe.hidden=!closest;
        if(!closest) return;
        const {x,y,z,f,i,px,py}=closest;
        probe.textContent="Indivíduo "+(i/3+1)+" · Geração "+displayed.generation+
            "\nx = "+fmt(x)+(dim>1?"\ny = "+fmt(y):"")+
            (dim>2?"\nAltura = "+fmt(z):"")+"\nFitness = "+fmt(f);
        probe.style.left=Math.max(0,Math.min(canvas.clientWidth-probe.offsetWidth,px+13))+"px";
        probe.style.top=Math.max(0,Math.min(canvas.clientHeight-probe.offsetHeight,py-probe.offsetHeight-8))+"px";
    }
    functions.onchange=()=>preview(functions.value,data.dimensions);
    trials.onchange=()=>{
        follow=false;switchView(name,dim,Number(trials.value));refresh(running);
    };
    seek.oninput=()=>{
        pause();follow=tail=false;index=Number(seek.value);refresh(running);
    };
    play.onclick=()=>{
        if(timer){pause();return}
        follow=tail=false;
        if(index===frames().length-1) index=0;
        play.textContent="Ⅱ";play.title="Pausar reprodução";play.setAttribute("aria-label",play.title);
        refresh(running);
        timer=setInterval(()=>{
            if(index<frames().length-1) index++;
            if(index>=frames().length-1) pause();
            refresh(running);
        },90);
    };
    el("live").onclick=()=>{
        if(!active) return;
        const pos=data.functions.indexOf(active.name);
        document.querySelectorAll("#tabs button")[pos].click();
        switchView(active.name,data.dimensions,active.trial);
        follow=true;refresh(running);
    };
    el("expand").onclick=()=>{
        if(document.fullscreenElement) document.exitFullscreen();
        else el("landscape").requestFullscreen();
    };
    el("focus").onclick=()=>{detail=!detail;mesh=null;home();refresh(running)};
    el("home").onclick=()=>{detail=false;mesh=null;home();refresh(running)};
    function zoom(factor,x=0,y=0) {
        const next=Math.min(12,Math.max(.5,camera.zoom*factor));
        camera.dx=x+(camera.dx-x)*next/camera.zoom;
        camera.dy=y+(camera.dy-y)*next/camera.zoom;
        camera.zoom=next;invalidate();
    }
    el("plus").onclick=()=>zoom(1.25);
    el("minus").onclick=()=>zoom(.8);
    canvas.onwheel=e=>{
        if(!camera || e.ctrlKey) return;
        e.preventDefault();
        zoom(e.deltaY>0 ? .88 : 1/.88,e.offsetX-canvas.clientWidth/2,e.offsetY-canvas.clientHeight/2+6);
    };
    function rotate(x,y){
        camera.yaw+=x;
        camera.pitch=Math.min(1.54,Math.max(.05,camera.pitch+y));invalidate();
    }
    canvas.onkeydown=e=>{
        const arrows={ArrowLeft:[-.1,0],ArrowRight:[.1,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]};
        if(arrows[e.key] && camera){e.preventDefault();rotate(...arrows[e.key])}
    };
    canvas.onpointerdown=e=>{
        if(!camera) return;
        canvas.setPointerCapture(e.pointerId);drag=e;inspect(e);
    };
    canvas.onpointermove=e=>{
        if(!drag){inspect(e);return}
        const dx=e.clientX-drag.clientX,dy=e.clientY-drag.clientY;
        if(e.shiftKey || dim===1){camera.dx+=dx;camera.dy+=dy;invalidate()}
        else rotate(dx*.009,dy*.008);
        drag=e;
    };
    canvas.onlostpointercapture=()=>{drag=null;invalidate()};
    canvas.onpointerleave=()=>{probe.hidden=true};
    new ResizeObserver(invalidate).observe(canvas);
    function sync(){
        if(!active) return;
        pause();
        const group=results[active.name];
        if(name!==active.name || dim!==data.dimensions || trial<active.trial || trial>=group.length)
            switchView(active.name,data.dimensions,active.trial);
        tail=true;
        refresh(true);
        return active.name;
    }
    return {reset,choose,preview,receive,refresh,sync,invalidate};
}
