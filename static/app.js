document.addEventListener("DOMContentLoaded", () => {
    let activeCore = "1";
    
    // Core selection handling
    document.querySelectorAll(".core-card").forEach(card => {
        card.addEventListener("click", async () => {
            document.querySelectorAll(".core-card").forEach(c => c.classList.remove("active"));
            card.classList.add("active");
            activeCore = card.dataset.core;
            
            try {
                const res = await fetch("/api/switch-core", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ core_id: activeCore })
                });
                const data = await res.json();
                appendTerminal(`[SYSTEM] Switched to Core ${activeCore}: ${data.message}`);
            } catch (err) {
                appendTerminal(`[ERROR] Failed to switch core: ${err}`);
            }
        });
    });

    // Query form submission
    const queryForm = document.getElementById("query-form");
    const outputConsole = document.getElementById("output-console");
    
    queryForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const queryInput = document.getElementById("query-input");
        const saveFile = document.getElementById("save-file").checked;
        const fetchCode = document.getElementById("fetch-code").checked;
        
        const query = queryInput.value.trim();
        if (!query) return;
        
        appendTerminal(`[FETCH] Dispatched task: "fetch ${query}" on Core ${activeCore}...`);
        
        try {
            const res = await fetch("/api/fetch", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    topic: query,
                    file: saveFile,
                    code: fetchCode
                })
            });
            const data = await res.json();
            if (data.error) {
                appendTerminal(`[ERROR] ${data.error}`);
            } else {
                appendTerminal(`[SUCCESS] Fetch complete! Result: ${JSON.stringify(data.result)}`);
                updateStatus();
            }
        } catch (err) {
            appendTerminal(`[ERROR] Request failed: ${err}`);
        }
    });

    // Diagnose package
    const diagnoseForm = document.getElementById("diagnose-form");
    diagnoseForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const pkgInput = document.getElementById("package-input");
        const pkg = pkgInput.value.trim();
        if (!pkg) return;
        
        appendTerminal(`[DIAGNOSE] Resolving dependency tree for "${pkg}"...`);
        
        try {
            const res = await fetch(`/api/diagnose/${pkg}`);
            const data = await res.json();
            if (data.error) {
                appendTerminal(`[ERROR] Diagnostic failed: ${data.error}`);
            } else {
                appendTerminal(`[SUCCESS] Diagnostics complete for ${pkg}. Rendering interactive tree...`);
                renderDiagnosticTree(data.tree);
                renderRemedyPlan(data.remedy);
            }
        } catch (err) {
            appendTerminal(`[ERROR] Diagnostic query failed: ${err}`);
        }
    });

    // Render collapsible tree
    function renderDiagnosticTree(node) {
        const container = document.getElementById("tree-display");
        container.innerHTML = ""; // Clear
        
        const root = document.createElement("div");
        root.className = "tree-node";
        
        const title = document.createElement("span");
        title.className = "node-title ok";
        title.innerHTML = `🛡️ <strong>${node.name}</strong> (v${node.version})`;
        root.appendChild(title);
        
        if (node.children && node.children.length > 0) {
            const childrenContainer = document.createElement("div");
            childrenContainer.className = "node-children";
            
            node.children.forEach(child => {
                childrenContainer.appendChild(buildTreeNode(child));
            });
            
            title.addEventListener("click", () => {
                childrenContainer.classList.toggle("collapsed");
            });
            
            root.appendChild(childrenContainer);
        }
        
        container.appendChild(root);
    }

    function buildTreeNode(node) {
        const div = document.createElement("div");
        div.className = "tree-node";
        
        const title = document.createElement("span");
        
        let statusClass = "ok";
        let statusSymbol = "✓";
        if (!node.local_ver) {
            statusClass = "missing";
            statusSymbol = "!";
        } else if (node.local_ver !== node.version) {
            // Check custom requirements or conflict triggers
            // Simple match rule for demo
        }
        
        title.className = `node-title ${statusClass}`;
        title.innerHTML = `[${statusSymbol}] ${node.name} (${node.specifier}) -> ${node.local_ver || "MISSING"}`;
        div.appendChild(title);
        
        if (node.children && node.children.length > 0) {
            const childrenContainer = document.createElement("div");
            childrenContainer.className = "node-children";
            
            node.children.forEach(child => {
                childrenContainer.appendChild(buildTreeNode(child));
            });
            
            title.addEventListener("click", () => {
                childrenContainer.classList.toggle("collapsed");
            });
            
            div.appendChild(childrenContainer);
        }
        
        return div;
    }

    function renderRemedyPlan(remedies) {
        const planContainer = document.getElementById("remedy-plan-container");
        const list = document.getElementById("remedy-plan");
        list.innerHTML = "";
        
        if (remedies && remedies.length > 0) {
            planContainer.style.display = "block";
            remedies.forEach(cmd => {
                const li = document.createElement("li");
                li.style.color = "#f59e0b";
                li.style.margin = "0.5rem 0";
                li.style.fontFamily = "monospace";
                li.textContent = `$ ${cmd}`;
                list.appendChild(li);
            });
        } else {
            planContainer.style.display = "none";
        }
    }

    function appendTerminal(text) {
        const div = document.createElement("div");
        div.textContent = `[${new Date().toLocaleTimeString()}] ${text}`;
        outputConsole.appendChild(div);
        outputConsole.scrollTop = outputConsole.scrollHeight;
    }

    // Update system status
    async function updateStatus() {
        try {
            const res = await fetch("/api/status");
            const data = await res.json();
            
            // Update active core
            document.querySelectorAll(".core-card").forEach(c => {
                if (c.dataset.core === data.current_core) {
                    c.classList.add("active");
                    activeCore = data.current_core;
                } else {
                    c.classList.remove("active");
                }
            });
            
            // Render persistent task queue
            const queueList = document.getElementById("queue-list");
            queueList.innerHTML = "";
            
            if (data.queue && data.queue.length > 0) {
                data.queue.forEach(task => {
                    const div = document.createElement("div");
                    div.className = "queue-item";
                    
                    const nameDiv = document.createElement("div");
                    nameDiv.innerHTML = `<span class="task-name">${task.func_name}</span><div class="task-meta">Core: ${task.core_name} | Payload: ${JSON.stringify(task.params)}</div>`;
                    
                    const badge = document.createElement("span");
                    badge.className = `badge ${task.status.toLowerCase()}`;
                    badge.textContent = task.status;
                    
                    div.appendChild(nameDiv);
                    div.appendChild(badge);
                    queueList.appendChild(div);
                });
            } else {
                queueList.innerHTML = `<p style="color: var(--text-secondary); text-align: center; font-size: 0.9rem;">No active queued tasks.</p>`;
            }
        } catch (err) {
            console.error("Status update error:", err);
        }
    }

    // Periodic pull
    setInterval(updateStatus, 3000);
    updateStatus();

    // RAG Search
    const ragForm = document.getElementById("rag-form");
    if(ragForm) {
        ragForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const ragInput = document.getElementById("rag-input").value.trim();
            if (!ragInput) return;
            const resultsContainer = document.getElementById("rag-results");
            resultsContainer.style.display = "block";
            resultsContainer.innerHTML = `<p>Loading AI response...</p>`;
            try {
                const res = await fetch("/api/rag", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ query: ragInput })
                });
                const data = await res.json();
                if (data.error) {
                    resultsContainer.innerHTML = `<p style="color:var(--accent-red)">${data.error}</p>`;
                } else {
                    let html = `<ul style="list-style-position: inside;">`;
                    if(data.results && data.results.length > 0) {
                        data.results.forEach(r => {
                            // r usually contains score and document or similar
                            html += `<li style="margin-bottom:0.5rem"><strong>Score:</strong> ${r.score !== undefined ? r.score.toFixed(3) : 'N/A'}<br><em>${r.doc_title || 'OS Doc'}</em><br>${r.content || JSON.stringify(r)}</li>`;
                        });
                    } else {
                        html += `<li>No relevant results found.</li>`;
                    }
                    html += `</ul>`;
                    resultsContainer.innerHTML = html;
                }
            } catch (err) {
                resultsContainer.innerHTML = `<p style="color:var(--accent-red)">${err}</p>`;
            }
        });
    }

    // Sandbox Execution
    const sandboxForm = document.getElementById("sandbox-form");
    const sandboxInput = document.getElementById("sandbox-input");
    const sandboxCode = document.getElementById("sandbox-code");

    if (sandboxInput && sandboxCode) {
        // Live syntax highlighting as user types
        sandboxInput.addEventListener("input", () => {
            sandboxCode.textContent = sandboxInput.value;
            Prism.highlightElement(sandboxCode);
        });

        // Initialize highlighting
        sandboxCode.textContent = sandboxInput.value;
        Prism.highlightElement(sandboxCode);
    }

    if(sandboxForm) {
        sandboxForm.addEventListener("submit", async (e) => {
            e.preventDefault();
            const code = sandboxInput.value;
            if (!code) return;
            const sandboxOutput = document.getElementById("sandbox-output");
            sandboxOutput.style.display = "block";
            sandboxOutput.innerHTML = `Running...`;
            try {
                const res = await fetch("/api/sandbox", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ code: code })
                });
                const data = await res.json();
                if (data.error) {
                    sandboxOutput.innerHTML = `<span style="color:var(--accent-red)">${data.error}</span>`;
                } else {
                    sandboxOutput.innerHTML = data.output || "Code executed successfully with no output.";
                }
            } catch (err) {
                sandboxOutput.innerHTML = `<span style="color:var(--accent-red)">${err}</span>`;
            }
        });
    }

    // Clear Logs Button Handler
    const clearLogsBtn = document.getElementById("clear-logs-btn");
    if (clearLogsBtn) {
        clearLogsBtn.addEventListener("click", () => {
            outputConsole.innerHTML = `<div>[SYSTEM] Logs cleared.</div>`;
        });
    }

    // Queue As Task Button Handler
    const queueTaskBtn = document.getElementById("queue-task-btn");
    if (queueTaskBtn) {
        queueTaskBtn.addEventListener("click", async () => {
            const queryInput = document.getElementById("query-input");
            const query = queryInput.value.trim();
            if (!query) {
                appendTerminal("[ERROR] Please enter a topic first to queue it!");
                return;
            }
            appendTerminal(`[QUEUE] Adding task "${query}" to SQLite Queue...`);
            try {
                const res = await fetch("/api/queue-task", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({
                        topic: query,
                        core_id: activeCore
                    })
                });
                const data = await res.json();
                if (data.error) {
                    appendTerminal(`[ERROR] ${data.error}`);
                } else {
                    appendTerminal(`[SUCCESS] ${data.message}`);
                    updateStatus();
                }
            } catch (err) {
                appendTerminal(`[ERROR] Failed to queue task: ${err}`);
            }
        });
    }

    // Telemetry Modal & Polling
    const telemetryBtn = document.getElementById("telemetry-btn");
    const telemetryModal = document.getElementById("telemetry-modal");
    const closeTelemetry = document.getElementById("close-telemetry");

    if (telemetryBtn && telemetryModal) {
        telemetryBtn.addEventListener("click", () => {
            telemetryModal.style.display = "flex";
            fetchTelemetry();
        });

        closeTelemetry.addEventListener("click", () => {
            telemetryModal.style.display = "none";
        });

        telemetryModal.addEventListener("click", (e) => {
            if (e.target === telemetryModal) {
                telemetryModal.style.display = "none";
            }
        });

        async function fetchTelemetry() {
            try {
                const res = await fetch("/api/telemetry");
                const data = await res.json();
                document.getElementById("cpu-stat").textContent = `${data.cpu.toFixed(1)}%`;
                document.getElementById("ram-stat").textContent = `${data.ram.toFixed(1)}%`;
                document.getElementById("thread-stat").textContent = `${data.active_threads}/${data.total_threads}`;
            } catch(e) {
                console.error("Telemetry fetch error", e);
            }
        }

        // Fetch every 20 seconds
        setInterval(fetchTelemetry, 20000);
    }
});
