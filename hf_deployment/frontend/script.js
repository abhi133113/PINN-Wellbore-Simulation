document.addEventListener("DOMContentLoaded", () => {
    const runBtn = document.getElementById("runPipelineBtn");
    const loader = document.getElementById("btnLoader");
    const terminal = document.getElementById("terminalOutput");
    const resultsSection = document.getElementById("resultsSection");
    const chartsGallery = document.getElementById("chartsGallery");
    const tubingInput = document.getElementById("tubingDiameter");
    const btnText = document.querySelector(".btn-text");

    runBtn.addEventListener("click", async () => {
        // UI reset
        runBtn.disabled = true;
        loader.style.display = "block";
        btnText.innerText = "Executing Pipeline...";
        terminal.innerHTML = "";
        resultsSection.classList.add("hidden");
        chartsGallery.innerHTML = "";
        
        const tubingDiameter = parseFloat(tubingInput.value);
        const thpParam = parseFloat(document.getElementById("thpInput").value);
        const gorParam = parseFloat(document.getElementById("gorInput").value);
        const wcParam = parseFloat(document.getElementById("wcInput").value);

        try {
            // Initiate the SSE/Streaming response
            const response = await fetch("/api/run", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ 
                    tubing_id_inch: tubingDiameter,
                    thp_psi: thpParam,
                    gor: gorParam,
                    wc: wcParam
                })
            });

            if (!response.body) throw new Error("ReadableStream not supported in this browser.");
            
            const reader = response.body.getReader();
            const decoder = new TextDecoder("utf-8");

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                
                const chunk = decoder.decode(value, { stream: true });
                terminal.appendChild(document.createTextNode(chunk));
                terminal.scrollTop = terminal.scrollHeight; // auto-scroll
            }

            // Pipeline finished, fetch results
            fetchResults();

        } catch (error) {
            terminal.innerHTML += `\nError: ${error.message}\n`;
        } finally {
            runBtn.disabled = false;
            loader.style.display = "none";
            btnText.innerText = "Execute Training Pipeline";
        }
    });

    async function fetchResults() {
        try {
            const res = await fetch("/api/results");
            const data = await res.json();
            
            if (data.images && data.images.length > 0) {
                resultsSection.classList.remove("hidden");
                // Reveal with small stagger animation
                data.images.forEach((imgUrl, idx) => {
                    setTimeout(() => {
                        const card = document.createElement("div");
                        card.className = "chart-card";
                        card.style.opacity = 0;
                        card.style.transform = "translateY(20px)";
                        card.style.transition = "all 0.5s ease";
                        
                        card.innerHTML = `<img src="${imgUrl}" alt="Validation Chart">`;
                        chartsGallery.appendChild(card);
                        
                        // force repaint
                        requestAnimationFrame(() => {
                            card.style.opacity = 1;
                            card.style.transform = "translateY(0)";
                        });
                    }, idx * 150); // stagger
                });
            }
        } catch (e) {
            console.error("Failed to load results", e);
        }
    }
});
