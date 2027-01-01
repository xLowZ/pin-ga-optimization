"use strict";

// The server chooses the width. The panel only formats the measured times.
function cpuPanel() {
    const button = $("#cpuProfile"), dialog = $("#cpuDialog");
    const runButton = $("#calibrate"), close = $("#cpuClose");
    let active = false, state, timer, sequence = 0;
    const tasks = n => n + (n === 1 ? " tarefa" : " tarefas");
    const integer = (key, min, max, fallback) => {
        const value = $("#"+key).valueAsNumber;
        return Number.isInteger(value) && value >= min && value <= max ? value : fallback;
    };
    function settings(){
        return {population: integer("population",3,5000,100),
            dimensions: integer("dimensions",1,100,2), tests: integer("tests",1,30,3)};
    }
    function results(){
        const index = Number($("#cpuCase").value);
        const times = state.times[index];
        const speeds = times.map((ms,i)=>(i+1)*1000/ms);
        const peak = Math.max(...speeds);
        const best = state.choices[index];
        $("#cpuBars").replaceChildren();
        speeds.forEach((speed,i)=>{
            const row = document.createElement("div");
            row.className = "cpuRow"+(i+1===best?" picked":"");
            const label = document.createElement("span");
            label.textContent = tasks(i+1);
            const bar = document.createElement("meter");
            bar.max = peak;
            bar.value = speed;
            bar.setAttribute("aria-label",label.textContent);
            const amount = document.createElement("span");
            amount.textContent = Math.round(speed).toLocaleString("pt-BR");
            row.title = times[i].toLocaleString("pt-BR",{maximumFractionDigits:3})+" ms por geração do grupo";
            row.append(label,bar,amount);
            $("#cpuBars").append(row);
        });
        $("#cpuTip").textContent = "Para "+state.tests+(state.tests===1?" teste":" testes")+
            " neste cenário, o modo automático recomenda "+tasks(best)+".";
    }
    function paint(){
        const cpu = state.machine;
        active = state.active;
        $("#cpuModel").textContent = cpu.model;
        $("#cpuSpecs").textContent = cpu.logical+" processadores lógicos · Limite de "+tasks(cpu.limit);
        const manual = Number($("#workers").value);
        const chosen = manual?Math.min(manual,state.tests,cpu.limit):state.workers;
        $("#cpuHint").textContent = active?"Calibrando…":(manual?"Manual":state.times?"Calibrado":"Padrão")+" · "+tasks(chosen);
        $("#cpuMessage").textContent = state.message;
        $("#cpuResults").hidden = active || !state.times;
        $("#cpuWorking").hidden = !active;
        close.hidden = active;
        runButton.disabled = running;
        runButton.textContent = active?"Cancelar calibração":state.times?"Recalibrar CPU":"Calibrar CPU";
        if(active){
            const percent = Math.round(100*state.completed/state.total);
            $("#cpuProgress").value = state.completed/state.total;
            $("#cpuPercent").textContent = percent+"%";
            const detail = state.detail;
            $("#cpuDetail").textContent = detail?
                detail[0].toLocaleString("pt-BR")+" indivíduos × "+detail[1]+"D · "+tasks(detail[2]):"Preparando as populações…";
        }else if(state.times){
            $("#cpuDate").textContent = "Calibrado em "+new Date(state.measured).toLocaleString("pt-BR");
            const select = $("#cpuCase");
            select.replaceChildren();
            state.cases.forEach(([size,dim],i)=>{
                select.add(new Option(size.toLocaleString("pt-BR")+" × "+dim+"D"+(i===state.case?" · mais próximo":""),i));
            });
            select.value = state.case;
            results();
        }
        $("#start").disabled = active;
    }
    async function request(action){
        const id = ++sequence;
        clearTimeout(timer);
        const params=settings();
        const reply=await fetch("/cpu/"+action,requests(params));
        if(!reply.ok) throw Error(await reply.text());
        const answer=await reply.json();
        if(id!==sequence) return;
        state={...answer,tests:params.tests};
        paint();
    }
    function failure(error){
        active=false;
        $("#start").disabled=false;
        close.hidden=false;
        runButton.disabled=false;
        runButton.textContent="Calibrar CPU";
        $("#cpuWorking").hidden=true;
        $("#cpuMessage").textContent=error.message||"Não foi possível consultar a CPU.";
        $("#cpuHint").textContent="Perfil indisponível";
    }
    async function calibrate(first){
        runButton.disabled=true;
        $("#start").disabled=true;
        try{
            await request(first?"auto":"start");
            if(active && !dialog.open) dialog.showModal();
            while(active){
                await new Promise(resolve=>setTimeout(resolve,180));
                await request("info");
            }
            if(first && dialog.open) dialog.close();
        }catch(error){ failure(error); }
        finally{ $("#start").disabled=false; }
    }
    function cancel(){
        runButton.disabled=true;
        fetch("/cpu/cancel",requests(settings())).catch(failure);
    }
    dialog.oncancel=e=>{if(active){e.preventDefault();cancel()}};
    close.onclick=()=>dialog.close();
    runButton.onclick=()=>active?cancel():calibrate(false);
    $("#cpuCase").onchange=results;
    button.onclick=()=>{
        dialog.showModal();
        if(!active) request("info").catch(failure);
    };
    function update(){
        if(active) return;
        clearTimeout(timer);
        timer=setTimeout(()=>request("info").catch(failure),160);
    }
    for(const id of ["workers","population","dimensions","tests"])
        $("#"+id).addEventListener("input",update);
    $("#settings").addEventListener("reset",update);
    return {start:()=>calibrate(true),busy:()=>active};
}
