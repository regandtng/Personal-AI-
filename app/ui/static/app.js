let currentSessionId = null;
let isGenerating = false;
let currentAbortController = null;
let sessionSearchQuery = "";
let sessionSearchTimer = null;

// DOM Elements
const sessionListEl = document.getElementById("session-list");
const sessionSearchInput = document.getElementById("session-search-input");
const btnNewChat = document.getElementById("btn-new-chat");
const chatMessagesEl = document.getElementById("chat-messages");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const btnSend = document.getElementById("btn-send");
const ollamaStatusEl = document.getElementById("ollama-status");
const ollamaStatusText = document.getElementById("ollama-status-text");
const resourceText = document.getElementById("resource-text");
const modelSelect = document.getElementById("model-select");
const btnUnload = document.getElementById("btn-unload");
const btnPinWindow = document.getElementById("btn-pin-window");
const btnAutoVision = document.getElementById("btn-auto-vision");
const btnAutoTts = document.getElementById("btn-auto-tts");
const btnMic = document.getElementById("btn-mic");
const inputContainer = document.getElementById("input-container");
const imagePreviewStrip = document.getElementById("image-preview-strip");
const imageFileInput = document.getElementById("image-file-input");
const btnAttachImage = document.getElementById("btn-attach-image");
const btnCaptureScreen = document.getElementById("btn-capture-screen");
const imageLightbox = document.getElementById("image-lightbox");
const lightboxImg = document.getElementById("lightbox-img");
const welcomeCard = document.getElementById("welcome-card");

// Vision state (mỗi phần tử: { dataUrl })
let pendingImages = [];
let autoVisionEnabled = false;

// Voice state
let autoTtsEnabled = false;
let isRecording = false;
let audioContext = null;
let mediaStream = null;
let scriptProcessor = null;
let recordedChunks = [];
const sharedAudio = new Audio();
let currentAudioUrl = null;
let currentTtsBtn = null;
let currentTtsOrigText = "";

function unlockAudioElement() {
    // Mở khóa quyền autoplay của thẻ Audio dùng chung trong lượt tương tác của người dùng
    if (sharedAudio.dataset.unlocked) return;
    sharedAudio.src = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
    sharedAudio.play().then(() => {
        sharedAudio.pause();
        sharedAudio.currentTime = 0;
        sharedAudio.dataset.unlocked = "1";
    }).catch(() => {});
}

// Memory Tab DOM Elements
const tabChats = document.getElementById("tab-chats");
const tabMemories = document.getElementById("tab-memories");
const viewSessions = document.getElementById("view-sessions");
const viewMemories = document.getElementById("view-memories");
const memCountEl = document.getElementById("mem-count");
const memoryListEl = document.getElementById("memory-list");
const btnAddMemory = document.getElementById("btn-add-memory");

// Initialize
document.addEventListener("DOMContentLoaded", async () => {
    setupPanelLayoutControls();
    setupInputAutoResize();
    setupSidebarTabs();
    setupSessionSearch();
    setupVoiceControls();
    setupVisionControls();
    await checkSystemStatus();
    await loadModels();
    await loadSessions();
    await loadMemories();
    
    // Poll system status gently (skipping while window is hidden)
    scheduleStatusPoll();
});

function setupPanelLayoutControls() {
    const sidebarEl = document.getElementById("sidebar");
    const sidebarResizer = document.getElementById("sidebar-resizer");
    const topBarEl = document.getElementById("top-bar");
    const btnCollapseSidebar = document.getElementById("btn-collapse-sidebar");
    const btnExpandSidebar = document.getElementById("btn-expand-sidebar");
    const btnCollapseTopbar = document.getElementById("btn-collapse-topbar");
    const floatingControls = document.getElementById("floating-panel-controls");
    const btnFloatSidebar = document.getElementById("btn-float-sidebar");
    const btnFloatTopbar = document.getElementById("btn-float-topbar");

    if (!sidebarEl || !topBarEl) return;

    let sidebarCollapsed = localStorage.getItem("pai_sidebar_collapsed") === "1";
    let topbarCollapsed = localStorage.getItem("pai_topbar_collapsed") === "1";
    const savedWidth = parseInt(localStorage.getItem("pai_sidebar_width") || "260", 10);
    if (!Number.isNaN(savedWidth) && savedWidth >= 190 && savedWidth <= 440) {
        sidebarEl.style.width = `${savedWidth}px`;
    }

    function applyPanelState() {
        sidebarEl.classList.toggle("collapsed", sidebarCollapsed);
        if (sidebarResizer) sidebarResizer.classList.toggle("hidden", sidebarCollapsed);
        topBarEl.classList.toggle("collapsed", topbarCollapsed);

        if (btnExpandSidebar) {
            btnExpandSidebar.classList.toggle("hidden", !sidebarCollapsed || topbarCollapsed);
        }
        if (floatingControls) {
            floatingControls.classList.toggle("hidden", !topbarCollapsed);
        }
        if (btnFloatSidebar) {
            btnFloatSidebar.classList.toggle("hidden", !(topbarCollapsed && sidebarCollapsed));
        }
        if (btnFloatTopbar) {
            btnFloatTopbar.classList.toggle("hidden", !topbarCollapsed);
        }
    }

    function toggleSidebar(forceState = null) {
        sidebarCollapsed = forceState !== null ? Boolean(forceState) : !sidebarCollapsed;
        localStorage.setItem("pai_sidebar_collapsed", sidebarCollapsed ? "1" : "0");
        applyPanelState();
    }

    function toggleTopbar(forceState = null) {
        topbarCollapsed = forceState !== null ? Boolean(forceState) : !topbarCollapsed;
        localStorage.setItem("pai_topbar_collapsed", topbarCollapsed ? "1" : "0");
        applyPanelState();
    }

    if (btnCollapseSidebar) btnCollapseSidebar.addEventListener("click", () => toggleSidebar(true));
    if (btnExpandSidebar) btnExpandSidebar.addEventListener("click", () => toggleSidebar(false));
    if (btnFloatSidebar) btnFloatSidebar.addEventListener("click", () => toggleSidebar(false));
    if (btnCollapseTopbar) btnCollapseTopbar.addEventListener("click", () => toggleTopbar(true));
    if (btnFloatTopbar) btnFloatTopbar.addEventListener("click", () => toggleTopbar(false));

    // Phím tắt nhanh: Ctrl+B ẩn/hiện Sidebar, Ctrl+Shift+H ẩn/hiện Top Bar
    document.addEventListener("keydown", (e) => {
        if (e.ctrlKey && !e.shiftKey && e.key.toLowerCase() === "b") {
            e.preventDefault();
            toggleSidebar();
        } else if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "h") {
            e.preventDefault();
            toggleTopbar();
        }
    });

    // Kéo cạnh phải để mở rộng / thu hẹp độ rộng Sidebar
    if (sidebarResizer) {
        let isResizing = false;
        sidebarResizer.addEventListener("mousedown", (e) => {
            if (sidebarCollapsed) return;
            isResizing = true;
            sidebarEl.classList.add("resizing");
            sidebarResizer.classList.add("active");
            document.body.style.cursor = "col-resize";
            e.preventDefault();
        });

        document.addEventListener("mousemove", (e) => {
            if (!isResizing) return;
            const nextWidth = Math.max(190, Math.min(440, e.clientX));
            sidebarEl.style.width = `${nextWidth}px`;
        });

        document.addEventListener("mouseup", () => {
            if (!isResizing) return;
            isResizing = false;
            sidebarEl.classList.remove("resizing");
            sidebarResizer.classList.remove("active");
            document.body.style.cursor = "";
            const finalWidth = parseInt(sidebarEl.style.width || "260", 10);
            if (!Number.isNaN(finalWidth)) {
                localStorage.setItem("pai_sidebar_width", String(finalWidth));
            }
        });

        sidebarResizer.addEventListener("dblclick", () => {
            sidebarEl.style.width = "260px";
            localStorage.setItem("pai_sidebar_width", "260");
        });
    }

    applyPanelState();
}

function scheduleStatusPoll() {
    setTimeout(async () => {
        if (!document.hidden) {
            await checkSystemStatus();
        }
        scheduleStatusPoll();
    }, 4500);
}

function setupSessionSearch() {
    if (!sessionSearchInput) return;
    sessionSearchInput.addEventListener("input", () => {
        clearTimeout(sessionSearchTimer);
        sessionSearchTimer = setTimeout(() => {
            sessionSearchQuery = sessionSearchInput.value.trim();
            loadSessions();
        }, 220);
    });
}

let activeMemoryFilter = "all";

// Setup Tab Switching (Chats vs Memories)
function setupSidebarTabs() {
    tabChats.addEventListener("click", () => {
        tabChats.classList.add("active");
        tabMemories.classList.remove("active");
        viewSessions.classList.add("active");
        viewMemories.classList.remove("active");
    });

    tabMemories.addEventListener("click", () => {
        tabMemories.classList.add("active");
        tabChats.classList.remove("active");
        viewMemories.classList.add("active");
        viewSessions.classList.remove("active");
        loadMemories();
    });

    const subtabsEl = document.getElementById("memory-subtabs");
    if (subtabsEl) {
        subtabsEl.querySelectorAll(".mem-filter-btn").forEach(btn => {
            btn.addEventListener("click", () => {
                activeMemoryFilter = btn.dataset.filter || "all";
                subtabsEl.querySelectorAll(".mem-filter-btn").forEach(b => b.classList.toggle("active", b === btn));
                loadMemories();
            });
        });
    }

    btnAddMemory.addEventListener("click", async () => {
        const text = prompt("Nhập thông tin bạn muốn Personal AI ghi nhớ lâu dài:\n(Ví dụ: Tôi thích lập trình Python)");
        if (!text || !text.trim()) return;

        try {
            await fetch("/api/memories", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ category: "fact", content: text.trim() })
            });
            await loadMemories();
        } catch (e) {
            alert("Lỗi khi lưu ký ức: " + e.message);
        }
    });
}

// Load and Render Hierarchical / Semantic / Entity / Episodic / Reflection Memories
async function loadMemories() {
    try {
        const res = await fetch("/api/memory/overview");
        const data = await res.json();
        const memories = data.memories || [];
        const entities = data.entities || [];
        const relations = data.relations || [];
        const episodes = data.episodes || [];
        const logs = data.reflection_logs || [];

        memCountEl.textContent = memories.length;
        memoryListEl.innerHTML = "";

        const catLabels = {
            user_profile: "Hồ sơ",
            preference: "Sở thích",
            project: "Dự án",
            fact: "Ghi chú"
        };
        const tierLabels = {
            working: "Tức thời",
            short_term: "Ngắn hạn",
            project: "Dự án",
            long_term: "Dài hạn"
        };

        if (activeMemoryFilter === "entities") {
            if (entities.length === 0) {
                memoryListEl.innerHTML = `<div style="font-size: 11.5px; color: var(--text-muted); text-align: center; padding: 24px 8px;">Chưa trích xuất được thực thể nào.</div>`;
                return;
            }
            entities.forEach(ent => {
                const card = document.createElement("div");
                card.className = "memory-card";
                const rels = relations.filter(r => r.subject_id === ent.id || r.object_id === ent.id);

                const topRow = document.createElement("div");
                topRow.className = "memory-top-row";
                const badge = document.createElement("span");
                badge.className = "memory-badge project";
                badge.textContent = `${ent.entity_type} · ×${ent.mention_count || 1}`;
                topRow.appendChild(badge);
                card.appendChild(topRow);

                const textEl = document.createElement("div");
                textEl.className = "memory-content-text";
                textEl.textContent = ent.name;
                card.appendChild(textEl);

                if (rels.length > 0) {
                    const tags = document.createElement("div");
                    tags.className = "memory-meta-tags";
                    rels.slice(0, 4).forEach(r => {
                        const pill = document.createElement("span");
                        pill.className = "mem-pill";
                        pill.textContent = r.subject_id === ent.id
                            ? `${r.relation} → ${r.object_name}`
                            : `${r.subject_name} → ${r.relation}`;
                        tags.appendChild(pill);
                    });
                    card.appendChild(tags);
                }
                memoryListEl.appendChild(card);
            });
            return;
        }

        if (activeMemoryFilter === "episodes") {
            if (episodes.length === 0) {
                memoryListEl.innerHTML = `<div style="font-size: 11.5px; color: var(--text-muted); text-align: center; padding: 24px 8px;">Chưa có sự kiện nào được ghi nhận.</div>`;
                return;
            }
            const epLabels = { milestone: "Cột mốc", issue: "Sự cố/Lỗi", decision: "Quyết định", task_progress: "Đang làm" };
            episodes.forEach(ep => {
                const card = document.createElement("div");
                card.className = "memory-card";
                const topRow = document.createElement("div");
                topRow.className = "memory-top-row";
                const badge = document.createElement("span");
                badge.className = "memory-badge preference";
                badge.textContent = `${epLabels[ep.event_type] || ep.event_type} · ${String(ep.occurred_at || "").slice(0, 16)}`;
                topRow.appendChild(badge);
                card.appendChild(topRow);

                const textEl = document.createElement("div");
                textEl.className = "memory-content-text";
                textEl.textContent = ep.summary;
                card.appendChild(textEl);
                memoryListEl.appendChild(card);
            });
            return;
        }

        if (activeMemoryFilter === "reflection") {
            if (logs.length === 0) {
                memoryListEl.innerHTML = `<div style="font-size: 11.5px; color: var(--text-muted); text-align: center; padding: 24px 8px;">Chưa có nhật ký tự phản tư nào.</div>`;
                return;
            }
            logs.forEach(lg => {
                const card = document.createElement("div");
                card.className = "memory-card";
                const topRow = document.createElement("div");
                topRow.className = "memory-top-row";
                const badge = document.createElement("span");
                badge.className = "memory-badge fact";
                badge.textContent = `${lg.action_type} · ${String(lg.created_at || "").slice(0, 16)}`;
                topRow.appendChild(badge);

                if (lg.action_type === "superseded" || lg.action_type === "added") {
                    const undoBtn = document.createElement("button");
                    undoBtn.className = "btn-undo-reflect";
                    undoBtn.textContent = "Hoàn tác";
                    undoBtn.addEventListener("click", async () => {
                        await fetch(`/api/memory/undo/${lg.id}`, { method: "POST" });
                        await loadMemories();
                    });
                    topRow.appendChild(undoBtn);
                }
                card.appendChild(topRow);

                const textEl = document.createElement("div");
                textEl.className = "memory-content-text";
                textEl.textContent = lg.summary;
                card.appendChild(textEl);
                memoryListEl.appendChild(card);
            });
            return;
        }

        const filteredMems = activeMemoryFilter === "project"
            ? memories.filter(m => m.tier === "project" || m.category === "project" || (m.project_id && m.project_id !== "global"))
            : memories;

        if (filteredMems.length > 0) {
            filteredMems.forEach(m => {
                const card = document.createElement("div");
                card.className = "memory-card";

                const topRow = document.createElement("div");
                topRow.className = "memory-top-row";
                const badge = document.createElement("span");
                badge.className = `memory-badge ${m.category}`;
                badge.textContent = catLabels[m.category] || m.category;
                const delBtn = document.createElement("button");
                delBtn.className = "btn-del-memory";
                delBtn.title = "Xóa ký ức này";
                delBtn.textContent = "✕";
                delBtn.addEventListener("click", async (e) => {
                    e.stopPropagation();
                    if (confirm("Bạn có chắc muốn xóa ký ức này?")) {
                        await fetch(`/api/memories/${m.id}`, { method: "DELETE" });
                        await loadMemories();
                    }
                });
                topRow.appendChild(badge);
                topRow.appendChild(delBtn);

                const contentEl = document.createElement("div");
                contentEl.className = "memory-content-text";
                contentEl.textContent = m.content;

                const metaTags = document.createElement("div");
                metaTags.className = "memory-meta-tags";
                const tierPill = document.createElement("span");
                tierPill.className = "mem-pill";
                tierPill.textContent = tierLabels[m.tier] || "Dài hạn";
                metaTags.appendChild(tierPill);

                if (m.project_id && m.project_id !== "global") {
                    const projPill = document.createElement("span");
                    projPill.className = "mem-pill";
                    projPill.textContent = `#${m.project_id}`;
                    metaTags.appendChild(projPill);
                }
                const confPill = document.createElement("span");
                confPill.className = "mem-pill";
                confPill.textContent = `${Math.round((m.confidence || 0.85) * 100)}%`;
                metaTags.appendChild(confPill);

                card.appendChild(topRow);
                card.appendChild(contentEl);
                card.appendChild(metaTags);
                memoryListEl.appendChild(card);
            });
        } else {
            memoryListEl.innerHTML = `<div style="font-size: 11.5px; color: var(--text-muted); text-align: center; padding: 24px 8px; line-height: 1.5;">Chưa có ký ức nào.<br>Hãy nói với AI:<br><em>"Hãy nhớ rằng tôi thích..."</em></div>`;
        }
    } catch (e) {
        console.error("Failed to load memories", e);
    }
}

const SEND_ICON_SVG = `<svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"></line><polyline points="5 12 12 5 19 12"></polyline></svg>`;
const STOP_ICON_SVG = `<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"></rect></svg>`;

function updateSendButtonState() {
    if (isGenerating) {
        btnSend.disabled = false;
        btnSend.type = "button";
        btnSend.classList.add("stop-mode");
        btnSend.title = "Dừng tạo phản hồi (Esc)";
        btnSend.innerHTML = STOP_ICON_SVG;
        return;
    }
    btnSend.type = "submit";
    btnSend.classList.remove("stop-mode");
    btnSend.title = "Gửi tin nhắn";
    btnSend.innerHTML = SEND_ICON_SVG;
    const hasContent = chatInput.value.trim().length > 0 || pendingImages.length > 0;
    btnSend.disabled = !hasContent;
}

// Auto-expand textarea & toggle send button
function setupInputAutoResize() {
    btnSend.addEventListener("click", (e) => {
        if (isGenerating && currentAbortController) {
            e.preventDefault();
            currentAbortController.abort();
        }
    });

    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && isGenerating && currentAbortController) {
            currentAbortController.abort();
        }
    });

    chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + "px";
        updateSendButtonState();
    });

    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (!isGenerating && (chatInput.value.trim() || pendingImages.length > 0)) {
                chatForm.requestSubmit();
            }
        }
    });
}

// System Health & Resource Monitor
async function checkSystemStatus() {
    try {
        const res = await fetch("/api/status");
        if (!res.ok) throw new Error("Status check failed");
        const data = await res.json();

        // Update Ollama status
        if (data.ollama && data.ollama.connected) {
            ollamaStatusEl.className = "status-pill online";
            ollamaStatusText.textContent = `Ollama: Sẵn sàng (${data.ollama.version || "v?"})`;
        } else {
            ollamaStatusEl.className = "status-pill offline";
            ollamaStatusText.textContent = "Ollama: Chưa kết nối";
        }

        // Update Resource status
        if (data.resources) {
            const r = data.resources;
            resourceText.textContent = `RAM: ${r.ram_used_gb}/${r.ram_total_gb} GB (${r.ram_percent}%) | CPU: ${r.cpu_percent}%`;
            
            if (r.is_memory_critical) {
                resourceText.style.color = "var(--danger)";
            } else if (r.is_memory_warning) {
                resourceText.style.color = "var(--warning)";
            } else {
                resourceText.style.color = "";
            }
        }
    } catch (err) {
        ollamaStatusEl.className = "status-pill offline";
        ollamaStatusText.textContent = "Hệ thống: Mất kết nối API";
    }
}

// Load Installed Models
async function loadModels() {
    try {
        const res = await fetch("/api/models");
        const data = await res.json();
        if (data.models && data.models.length > 0) {
            modelSelect.innerHTML = "";
            data.models.forEach(m => {
                const opt = document.createElement("option");
                opt.value = m.name;
                opt.textContent = m.name;
                modelSelect.appendChild(opt);
            });
            if (data.default_model && data.models.some(m => m.name === data.default_model)) {
                modelSelect.value = data.default_model;
            }
        }
    } catch (err) {
        console.warn("Could not load models list", err);
    }
}

// Unload Model from RAM
btnUnload.addEventListener("click", async () => {
    const selectedModel = modelSelect.value;
    if (!selectedModel) return;

    try {
        btnUnload.disabled = true;
        btnUnload.textContent = "Đang giải phóng...";
        const res = await fetch("/api/models/unload", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_name: selectedModel })
        });
        const result = await res.json();
        if (result.success) {
            alert(`Đã giải phóng model '${selectedModel}' khỏi RAM.`);
            await checkSystemStatus();
        }
    } catch (err) {
        alert("Lỗi khi giải phóng model: " + err.message);
    } finally {
        btnUnload.disabled = false;
        btnUnload.textContent = "Giải phóng RAM";
    }
});

// Load Sessions List
async function loadSessions() {
    try {
        const url = sessionSearchQuery
            ? `/api/sessions?q=${encodeURIComponent(sessionSearchQuery)}`
            : "/api/sessions";
        const res = await fetch(url);
        const data = await res.json();
        sessionListEl.innerHTML = "";

        if (data.sessions && data.sessions.length > 0) {
            data.sessions.forEach(sess => {
                renderSessionItem(sess);
            });

            // Select the most recent session if none selected (only when not filtering empty)
            if (!currentSessionId && !sessionSearchQuery) {
                selectSession(data.sessions[0].id);
            }
        } else if (sessionSearchQuery) {
            sessionListEl.innerHTML = `<div style="font-size: 12px; color: var(--text-muted); text-align: center; padding: 18px 8px;">Không tìm thấy hội thoại phù hợp.</div>`;
        } else {
            // Create initial session if empty
            await createNewSession("Hội thoại đầu tiên");
        }
    } catch (err) {
        console.error("Failed to load sessions:", err);
    }
}

function renderSessionItem(sess) {
    const item = document.createElement("div");
    item.className = `session-item ${sess.id === currentSessionId ? "active" : ""}`;
    item.dataset.id = sess.id;

    const titleSpan = document.createElement("span");
    titleSpan.className = "session-title-text";
    titleSpan.textContent = sess.title || "Cuộc trò chuyện mới";

    if (sess.project_id && sess.project_id !== "default") {
        const projBadge = document.createElement("span");
        projBadge.className = "session-project-badge";
        projBadge.textContent = sess.project_id;
        projBadge.title = `Dự án: ${sess.project_id}`;
        item.appendChild(projBadge);
    }

    const actions = document.createElement("div");
    actions.className = "session-actions";

    const projBtn = document.createElement("button");
    projBtn.className = "btn-rename-session";
    projBtn.textContent = "📁";
    projBtn.title = "Gắn dự án cho hội thoại";
    projBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const nextProj = prompt("Nhập mã dự án cho hội thoại này (để trống = default):", sess.project_id || "default");
        if (nextProj !== null) {
            await fetch(`/api/sessions/${sess.id}`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ project_id: nextProj.trim() || "default" })
            });
            await loadSessions();
        }
    });

    const renameBtn = document.createElement("button");
    renameBtn.className = "btn-rename-session";
    renameBtn.textContent = "✎";
    renameBtn.title = "Đổi tên hội thoại";
    renameBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const nextTitle = prompt("Nhập tên mới cho cuộc hội thoại:", sess.title || "");
        if (nextTitle && nextTitle.trim()) {
            await fetch(`/api/sessions/${sess.id}`, {
                method: "PATCH",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ title: nextTitle.trim() })
            });
            await loadSessions();
        }
    });

    const delBtn = document.createElement("button");
    delBtn.className = "btn-del-session";
    delBtn.textContent = "✕";
    delBtn.title = "Xóa cuộc hội thoại";
    delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        if (confirm("Bạn có chắc muốn xóa cuộc hội thoại này?")) {
            await deleteSession(sess.id);
        }
    });

    actions.appendChild(projBtn);
    actions.appendChild(renameBtn);
    actions.appendChild(delBtn);

    item.prepend(titleSpan);
    item.appendChild(actions);

    item.addEventListener("click", () => {
        selectSession(sess.id);
    });

    sessionListEl.appendChild(item);
}

// Create New Session
async function createNewSession(title = null) {
    try {
        const res = await fetch("/api/sessions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: title })
        });
        const newSess = await res.json();
        currentSessionId = newSess.id;
        await loadSessions();
        selectSession(newSess.id);
    } catch (err) {
        console.error("Failed to create session:", err);
    }
}

btnNewChat.addEventListener("click", () => {
    createNewSession("Cuộc trò chuyện mới");
});

function buildMessageElement(role, content, meta = null) {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    if (meta && meta.screenWindow) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "screen-watch-chip";
        chip.textContent = `👁️ Đã quan sát: ${meta.screenWindow}`;
        if (Array.isArray(meta.images) && meta.images.length > 0) {
            chip.title = "Nhấn để xem ảnh màn hình AI đã quan sát";
            chip.addEventListener("click", () => openLightbox(meta.images[0]));
        }
        row.appendChild(chip);
    } else if (meta && Array.isArray(meta.images) && meta.images.length > 0) {
        const imgGrid = document.createElement("div");
        imgGrid.className = "message-images";
        meta.images.forEach(src => {
            const img = document.createElement("img");
            img.className = "message-image-thumb";
            img.src = src;
            img.alt = "Ảnh đính kèm";
            img.addEventListener("click", () => openLightbox(src));
            imgGrid.appendChild(img);
        });
        bubble.appendChild(imgGrid);
    }

    const textNode = document.createElement("div");
    textNode.className = "message-text";
    if (content) {
        textNode.textContent = content;
    }
    bubble.appendChild(textNode);

    if (meta && role === "assistant" && (meta.duration_ms || meta.model)) {
        const metaDiv = document.createElement("div");
        metaDiv.className = "message-meta";
        const parts = [];
        if (meta.model) parts.push(`Model: ${meta.model}`);
        if (meta.duration_ms) parts.push(`${(meta.duration_ms / 1000).toFixed(2)}s`);
        metaDiv.textContent = parts.join(" · ");
        if (content) {
            metaDiv.appendChild(createTtsButton(content));
        }
        bubble.appendChild(metaDiv);
    }

    row.appendChild(bubble);
    return { row, bubble, textNode };
}

function parseStoredMessageMeta(msg) {
    let parsedImages = [];
    let screenWindow = null;
    if (msg.images_json) {
        try {
            const parsed = JSON.parse(msg.images_json);
            if (Array.isArray(parsed)) {
                parsedImages = parsed;
            } else if (parsed && parsed.mode === "auto_screen") {
                screenWindow = parsed.window || "Màn hình Desktop";
                parsedImages = Array.isArray(parsed.images) ? parsed.images : [];
            }
        } catch (_) {}
    }
    return {
        model: msg.model,
        duration_ms: msg.duration_ms,
        images: parsedImages,
        screenWindow: screenWindow
    };
}

// Select Session & Load History (với phân trang tin nhắn cũ)
async function selectSession(sessionId) {
    currentSessionId = sessionId;

    // Update active highlight in sidebar
    document.querySelectorAll(".session-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === sessionId);
    });

    // Clear chat area
    chatMessagesEl.innerHTML = "";

    try {
        const res = await fetch(`/api/sessions/${sessionId}/messages?limit=100`);
        const data = await res.json();

        if (data.messages && data.messages.length > 0) {
            if (data.has_more) {
                renderLoadMoreBanner(sessionId, data.messages[0].id);
            }
            const frag = document.createDocumentFragment();
            data.messages.forEach(msg => {
                const { row } = buildMessageElement(msg.role, msg.content, parseStoredMessageMeta(msg));
                frag.appendChild(row);
            });
            chatMessagesEl.appendChild(frag);
        } else {
            // Show welcome card
            chatMessagesEl.appendChild(welcomeCard);
        }
        scrollToBottom();
    } catch (err) {
        console.error("Error loading messages:", err);
    }
}

function renderLoadMoreBanner(sessionId, oldestMessageId) {
    const wrap = document.createElement("div");
    wrap.className = "load-more-wrap";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-load-more";
    btn.textContent = "↑ Tải thêm tin nhắn cũ";
    btn.addEventListener("click", async () => {
        btn.disabled = true;
        btn.textContent = "Đang tải...";
        try {
            const prevHeight = chatMessagesEl.scrollHeight;
            const res = await fetch(`/api/sessions/${sessionId}/messages?limit=100&before_id=${oldestMessageId}`);
            const data = await res.json();
            wrap.remove();
            if (data.messages && data.messages.length > 0) {
                const frag = document.createDocumentFragment();
                if (data.has_more) {
                    renderLoadMoreBanner(sessionId, data.messages[0].id);
                }
                data.messages.forEach(msg => {
                    const { row } = buildMessageElement(msg.role, msg.content, parseStoredMessageMeta(msg));
                    frag.appendChild(row);
                });
                const existingBanner = chatMessagesEl.querySelector(".load-more-wrap");
                if (existingBanner) {
                    existingBanner.after(frag);
                } else {
                    chatMessagesEl.prepend(frag);
                }
                chatMessagesEl.scrollTop += (chatMessagesEl.scrollHeight - prevHeight);
            }
        } catch (err) {
            btn.disabled = false;
            btn.textContent = "↑ Thử tải lại tin nhắn cũ";
        }
    });
    wrap.appendChild(btn);
    chatMessagesEl.prepend(wrap);
}

// Delete Session
async function deleteSession(sessionId) {
    try {
        await fetch(`/api/sessions/${sessionId}`, { method: "DELETE" });
        if (currentSessionId === sessionId) {
            currentSessionId = null;
        }
        await loadSessions();
    } catch (err) {
        console.error("Failed to delete session:", err);
    }
}

// Append Message Bubble
function appendMessageBubble(role, content, meta = null) {
    if (welcomeCard.parentElement) {
        welcomeCard.remove();
    }
    const { row, bubble } = buildMessageElement(role, content, meta);
    chatMessagesEl.appendChild(row);
    scrollToBottom();
    return bubble;
}

function isNearBottom(threshold = 90) {
    return (chatMessagesEl.scrollHeight - chatMessagesEl.scrollTop - chatMessagesEl.clientHeight) <= threshold;
}

function scrollToBottom(force = true) {
    if (force || isNearBottom()) {
        chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
    }
}

// Handle Chat Form Submit
chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = chatInput.value.trim();
    let sentImages = pendingImages.map(item => item.dataUrl);
    if ((!message && sentImages.length === 0) || isGenerating) return;

    if (!currentSessionId) {
        await createNewSession();
    }

    if (autoTtsEnabled) {
        unlockAudioElement();
    }

    isGenerating = true;
    updateSendButtonState();

    let isAutoScreen = false;
    let screenWindow = null;
    let openWindows = null;
    if (autoVisionEnabled && sentImages.length === 0) {
        try {
            const capRes = await fetch("/api/vision/capture", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ auto_screen: true })
            });
            if (capRes.ok) {
                const capData = await capRes.json();
                if (capData && capData.data_url) {
                    sentImages = [capData.data_url];
                    isAutoScreen = true;
                    screenWindow = capData.window_label || "Màn hình Desktop";
                    openWindows = Array.isArray(capData.open_windows) ? capData.open_windows : null;
                }
            }
        } catch (capErr) {
            console.warn("Auto screen capture failed:", capErr);
        }
    }

    // Append User Message (ẩn ảnh chụp tự động thành chip gọn nếu đang bật Auto Vision)
    const userBubbleMeta = sentImages.length > 0
        ? (isAutoScreen ? { images: sentImages, screenWindow } : { images: sentImages })
        : null;
    appendMessageBubble("user", message, userBubbleMeta);
    chatInput.value = "";
    chatInput.style.height = "auto";
    pendingImages = [];
    renderImagePreviews();
    
    // Create empty Assistant bubble for streaming
    const assistantBubble = appendMessageBubble("assistant", "");
    const assistantTextEl = assistantBubble.querySelector(".message-text");
    currentAbortController = new AbortController();

    let fullText = "";
    let rafPending = false;
    let lastTtsBtn = null;
    let autoTtsTriggered = false;

    const flushStreamingText = () => {
        rafPending = false;
        const shouldFollow = isNearBottom();
        assistantTextEl.textContent = fullText;
        if (shouldFollow) {
            scrollToBottom(true);
        }
    };

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            signal: currentAbortController.signal,
            body: JSON.stringify({
                session_id: currentSessionId,
                message: message,
                model: modelSelect.value,
                images: sentImages,
                auto_screen: isAutoScreen,
                screen_window: screenWindow,
                open_windows: openWindows
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let sseBuffer = "";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;

            sseBuffer += decoder.decode(value, { stream: true });
            const lines = sseBuffer.split("\n");
            sseBuffer = lines.pop() || "";

            for (const line of lines) {
                const trimmedLine = line.trim();
                if (trimmedLine.startsWith("data: ")) {
                    try {
                        const payload = JSON.parse(trimmedLine.slice(6));
                        
                        if (payload.type === "token") {
                            fullText += payload.content;
                            if (!rafPending) {
                                rafPending = true;
                                requestAnimationFrame(flushStreamingText);
                            }
                        } else if (payload.type === "memory_saved") {
                            const chip = document.createElement("div");
                            chip.className = "memory-saved-chip";
                            chip.innerHTML = `<span>🧠</span> <span>${payload.content}</span>`;
                            assistantBubble.parentElement.insertBefore(chip, assistantBubble);
                            loadMemories();
                        } else if (payload.type === "warning") {
                            const warnEl = document.createElement("div");
                            warnEl.style.color = "var(--warning)";
                            warnEl.style.fontSize = "12px";
                            warnEl.style.marginBottom = "6px";
                            warnEl.textContent = payload.content;
                            assistantBubble.insertBefore(warnEl, assistantTextEl);
                        } else if (payload.type === "error") {
                            assistantTextEl.textContent = "⚠️ " + payload.content;
                            assistantTextEl.style.color = "var(--danger)";
                        } else if (payload.type === "done") {
                            flushStreamingText();
                            if (payload.stats) {
                                const metaDiv = document.createElement("div");
                                metaDiv.className = "message-meta";
                                const dur = (payload.stats.duration_ms / 1000).toFixed(2);
                                metaDiv.textContent = `Model: ${payload.stats.model} · ${dur}s · ${payload.stats.tokens_out} tokens`;
                                if (fullText) {
                                    lastTtsBtn = createTtsButton(fullText);
                                    metaDiv.appendChild(lastTtsBtn);
                                }
                                assistantBubble.appendChild(metaDiv);
                            }
                            if (autoTtsEnabled && fullText && !autoTtsTriggered) {
                                autoTtsTriggered = true;
                                playTTS(fullText, lastTtsBtn);
                            }
                        }
                    } catch (parseErr) {
                        // ignore keep-alive or malformed fragments
                    }
                }
            }
        }

        flushStreamingText();
        if (autoTtsEnabled && fullText && !autoTtsTriggered) {
            autoTtsTriggered = true;
            playTTS(fullText, lastTtsBtn);
        }

        // Refresh sessions list to update timestamp & auto-title, plus live memories after background reflection
        await loadSessions();
        setTimeout(() => { loadMemories(); }, 600);

    } catch (err) {
        if (err && err.name === "AbortError") {
            flushStreamingText();
            const stopNote = document.createElement("div");
            stopNote.className = "message-meta";
            stopNote.textContent = "⏹ Đã dừng tạo phản hồi";
            assistantBubble.appendChild(stopNote);
            await loadSessions();
        } else {
            assistantTextEl.textContent = "⚠️ Đã xảy ra lỗi kết nối: " + err.message;
            assistantTextEl.style.color = "var(--danger)";
        }
    } finally {
        currentAbortController = null;
        isGenerating = false;
        updateSendButtonState();
        chatInput.focus();
    }
});


// =========================================
// Voice Controls (100% Offline STT & TTS)
// =========================================
function setupVoiceControls() {
    if (btnAutoTts) {
        btnAutoTts.addEventListener("click", () => {
            autoTtsEnabled = !autoTtsEnabled;
            btnAutoTts.classList.toggle("active", autoTtsEnabled);
            btnAutoTts.textContent = autoTtsEnabled ? "🔊 Tự đọc: Bật" : "🔊 Tự đọc: Tắt";
            if (autoTtsEnabled) {
                unlockAudioElement();
            } else {
                stopCurrentTts();
            }
        });
    }

    if (btnMic) {
        btnMic.addEventListener("click", async () => {
            if (isRecording) {
                await stopRecordingAndTranscribe();
            } else {
                await startRecording();
            }
        });
    }
}

function stopCurrentTts() {
    sharedAudio.pause();
    sharedAudio.currentTime = 0;
    if (currentAudioUrl) {
        URL.revokeObjectURL(currentAudioUrl);
        currentAudioUrl = null;
    }
    if (currentTtsBtn) {
        currentTtsBtn.textContent = currentTtsOrigText || "🔊 Nghe";
        currentTtsBtn = null;
    }
}

function createTtsButton(text) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn-tts-inline";
    btn.textContent = "🔊 Nghe";
    btn.title = "Đọc phản hồi bằng giọng nói cục bộ";
    btn.addEventListener("click", () => {
        if (currentTtsBtn === btn && !sharedAudio.paused) {
            stopCurrentTts();
            return;
        }
        playTTS(text, btn);
    });
    return btn;
}

async function playTTS(text, btnEl = null) {
    if (!text || !text.trim()) return;
    stopCurrentTts();

    const origText = btnEl ? btnEl.textContent : "🔊 Nghe";
    currentTtsBtn = btnEl;
    currentTtsOrigText = origText;
    if (btnEl) btnEl.textContent = "⏳ Đang tạo...";

    try {
        const res = await fetch("/api/voice/tts", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text })
        });
        if (!res.ok) throw new Error("TTS lỗi " + res.status);
        const blob = await res.blob();
        const url = URL.createObjectURL(blob);
        currentAudioUrl = url;
        sharedAudio.src = url;
        sharedAudio.playbackRate = 1.25;
        if (btnEl) btnEl.textContent = "⏹ Đang đọc";
        sharedAudio.onended = () => {
            if (currentAudioUrl === url) {
                URL.revokeObjectURL(url);
                currentAudioUrl = null;
            }
            if (currentTtsBtn === btnEl && btnEl) {
                btnEl.textContent = origText;
                currentTtsBtn = null;
            }
        };
        await sharedAudio.play();
    } catch (e) {
        console.error("TTS error:", e);
        if (btnEl) btnEl.textContent = origText;
        if (currentTtsBtn === btnEl) currentTtsBtn = null;
    }
}

async function startRecording() {
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        try {
            audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        } catch (_) {
            audioContext = new (window.AudioContext || window.webkitAudioContext)();
        }
        const source = audioContext.createMediaStreamSource(mediaStream);
        scriptProcessor = audioContext.createScriptProcessor(4096, 1, 1);
        recordedChunks = [];

        scriptProcessor.onaudioprocess = (e) => {
            if (!isRecording) return;
            const channelData = e.inputBuffer.getChannelData(0);
            recordedChunks.push(new Float32Array(channelData));
        };

        source.connect(scriptProcessor);
        scriptProcessor.connect(audioContext.destination);

        isRecording = true;
        btnMic.classList.add("recording");
        btnMic.title = "Đang ghi âm... Nhấn lần nữa để dừng";
    } catch (e) {
        alert("Không thể truy cập Microphone: " + e.message);
    }
}

async function stopRecordingAndTranscribe() {
    btnMic.classList.remove("recording");
    btnMic.classList.add("processing");
    btnMic.title = "Đang chuyển giọng nói thành văn bản...";

    // Chờ thêm 250ms để thu nốt âm cuối cùng trong buffer trước khi ngắt mic
    await new Promise(resolve => setTimeout(resolve, 250));
    isRecording = false;

    const sampleRate = audioContext ? audioContext.sampleRate : 16000;
    if (scriptProcessor) scriptProcessor.disconnect();
    if (mediaStream) mediaStream.getTracks().forEach(t => t.stop());
    if (audioContext) await audioContext.close();

    try {
        const wavBlob = encodeWav16k(recordedChunks, sampleRate);
        const res = await fetch("/api/voice/stt", {
            method: "POST",
            headers: { "Content-Type": "audio/wav" },
            body: wavBlob
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || "STT lỗi");
        if (data.text) {
            chatInput.value = (chatInput.value ? chatInput.value + " " : "") + data.text;
            chatInput.dispatchEvent(new Event("input"));
            chatInput.focus();
        }
    } catch (e) {
        alert("Lỗi nhận diện giọng nói: " + e.message);
    } finally {
        btnMic.classList.remove("processing");
        btnMic.title = "Nhấn để nói (STT cục bộ)";
        recordedChunks = [];
    }
}

function encodeWav16k(chunks, inputSampleRate) {
    let totalLen = 0;
    for (const c of chunks) totalLen += c.length;
    const merged = new Float32Array(totalLen);
    let offset = 0;
    for (const c of chunks) {
        merged.set(c, offset);
        offset += c.length;
    }

    const targetRate = 16000;
    let samples = merged;
    if (inputSampleRate > targetRate) {
        const ratio = inputSampleRate / targetRate;
        const newLen = Math.floor(merged.length / ratio);
        samples = new Float32Array(newLen);
        for (let i = 0; i < newLen; i++) {
            const start = Math.floor(i * ratio);
            const end = Math.min(Math.floor((i + 1) * ratio), merged.length);
            let sum = 0;
            for (let j = start; j < end; j++) sum += merged[j];
            samples[i] = end > start ? sum / (end - start) : 0;
        }
    } else if (inputSampleRate < targetRate) {
        const ratio = inputSampleRate / targetRate;
        const newLen = Math.round(merged.length / ratio);
        samples = new Float32Array(newLen);
        for (let i = 0; i < newLen; i++) {
            samples[i] = merged[Math.min(Math.floor(i * ratio), merged.length - 1)];
        }
    }

    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeStr = (pos, str) => {
        for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
    };

    writeStr(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, targetRate, true);
    view.setUint32(28, targetRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, samples.length * 2, true);

    let idx = 44;
    for (let i = 0; i < samples.length; i++, idx += 2) {
        const s = Math.max(-1, Math.min(1, samples[i]));
        view.setInt16(idx, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([view], { type: "audio/wav" });
}


// =========================================
// Vision Controls (Image Attach, Paste, Drop, Screen Capture)
// =========================================
function setupVisionControls() {
    const btnMiniWidget = document.getElementById("btn-mini-widget");
    const btnExpandMini = document.getElementById("btn-expand-mini");
    const btnUnpinMini = document.getElementById("btn-unpin-mini");
    let currentPinMode = "normal";

    window.syncPinState = (stateOrBool) => {
        const mode = typeof stateOrBool === "string"
            ? stateOrBool
            : (stateOrBool ? "pinned" : "normal");
        currentPinMode = mode;
        const isCompact = mode !== "normal";
        const isMini = mode === "mini";

        document.body.classList.toggle("compact-mode", isCompact);
        document.body.classList.toggle("mini-widget-mode", isMini);
        if (btnPinWindow) {
            btnPinWindow.classList.toggle("active", isCompact);
            btnPinWindow.textContent = isCompact ? "📌 Bỏ ghim" : "📌 Ghim";
        }
        if (btnMiniWidget) {
            btnMiniWidget.classList.toggle("hidden", mode !== "pinned");
        }
        if (btnExpandMini) btnExpandMini.classList.toggle("hidden", !isMini);
        if (btnUnpinMini) btnUnpinMini.classList.toggle("hidden", !isMini);
    };

    if (btnPinWindow) {
        let isPinBusy = false;
        let resizeUnpinTimer = null;

        const applyPinMode = async (mode) => {
            if (!window.pywebview || !window.pywebview.api || isPinBusy) return;
            isPinBusy = true;
            try {
                const fn = window.pywebview.api.set_pin_mode || window.pywebview.api.toggle_compact_pin;
                const res = window.pywebview.api.set_pin_mode
                    ? await window.pywebview.api.set_pin_mode(mode)
                    : await window.pywebview.api.toggle_compact_pin();
                window.syncPinState((res && res.mode) || (res && res.pinned ? "pinned" : "normal"));
            } catch (err) {
                console.warn("Pin mode error:", err);
            } finally {
                setTimeout(() => { isPinBusy = false; }, 120);
            }
        };

        const enablePinBtn = () => {
            if (window.pywebview && window.pywebview.api) {
                btnPinWindow.classList.remove("hidden");
            }
        };
        enablePinBtn();
        window.addEventListener("pywebviewready", enablePinBtn);

        btnPinWindow.addEventListener("click", () => {
            applyPinMode(currentPinMode === "normal" ? "pinned" : "normal");
        });
        if (btnMiniWidget) {
            btnMiniWidget.addEventListener("click", () => applyPinMode("mini"));
        }
        if (btnExpandMini) {
            btnExpandMini.addEventListener("click", () => applyPinMode("pinned"));
        }
        if (btnUnpinMini) {
            btnUnpinMini.addEventListener("click", () => applyPinMode("normal"));
        }

        // Gửi câu hỏi khi đang ở Mini-Bar -> tự mở lên khung Ghim để đọc phản hồi
        if (chatForm) {
            chatForm.addEventListener("submit", () => {
                if (currentPinMode === "mini") {
                    applyPinMode("pinned");
                }
            }, true);
        }

        // Phím tắt Ctrl+Shift+P bật/tắt Ghim nhanh
        document.addEventListener("keydown", (e) => {
            if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "p") {
                e.preventDefault();
                applyPinMode(currentPinMode === "normal" ? "pinned" : "normal");
            }
        });

        window.addEventListener("resize", () => {
            if (isPinBusy || currentPinMode === "normal") return;
            if (window.innerWidth > 680) {
                clearTimeout(resizeUnpinTimer);
                resizeUnpinTimer = setTimeout(() => {
                    if (!isPinBusy && currentPinMode !== "normal" && window.innerWidth > 680) {
                        window.syncPinState("normal");
                        if (window.pywebview && window.pywebview.api && window.pywebview.api.unpin_if_compact) {
                            window.pywebview.api.unpin_if_compact().catch(() => {});
                        }
                    }
                }, 80);
            }
        });
    }

    if (btnAutoVision) {
        btnAutoVision.addEventListener("click", () => {
            autoVisionEnabled = !autoVisionEnabled;
            btnAutoVision.classList.toggle("active", autoVisionEnabled);
            btnAutoVision.textContent = autoVisionEnabled ? "👁️ Nhìn màn hình: Bật" : "👁️ Nhìn màn hình: Tắt";
        });
    }

    if (btnAttachImage && imageFileInput) {
        btnAttachImage.addEventListener("click", () => imageFileInput.click());
        imageFileInput.addEventListener("change", async (e) => {
            const files = Array.from(e.target.files || []);
            for (const file of files) {
                await addPendingImageFile(file);
            }
            imageFileInput.value = "";
        });
    }

    if (btnCaptureScreen) {
        btnCaptureScreen.addEventListener("click", async () => {
            if (pendingImages.length >= 4) {
                alert("Mỗi lượt chỉ đính kèm tối đa 4 ảnh.");
                return;
            }
            btnCaptureScreen.disabled = true;
            try {
                const res = await fetch("/api/vision/capture", { method: "POST" });
                const data = await res.json();
                if (!res.ok) throw new Error(data.detail || "Không thể chụp màn hình");
                pendingImages.push({ dataUrl: data.data_url });
                renderImagePreviews();
                updateSendButtonState();
                chatInput.focus();
            } catch (err) {
                alert("Lỗi chụp màn hình: " + err.message);
            } finally {
                btnCaptureScreen.disabled = false;
            }
        });
    }

    // Dán ảnh trực tiếp bằng Ctrl+V (ví dụ sau khi dùng Win+Shift+S)
    document.addEventListener("paste", async (e) => {
        const items = e.clipboardData ? Array.from(e.clipboardData.items) : [];
        const imageItems = items.filter(it => it.type && it.type.startsWith("image/"));
        if (imageItems.length === 0) return;
        e.preventDefault();
        for (const item of imageItems) {
            const file = item.getAsFile();
            if (file) await addPendingImageFile(file);
        }
    });

    // Kéo thả ảnh vào khung nhập liệu
    if (inputContainer) {
        inputContainer.addEventListener("dragover", (e) => {
            e.preventDefault();
            inputContainer.classList.add("drag-over");
        });
        inputContainer.addEventListener("dragleave", () => {
            inputContainer.classList.remove("drag-over");
        });
        inputContainer.addEventListener("drop", async (e) => {
            e.preventDefault();
            inputContainer.classList.remove("drag-over");
            const files = Array.from(e.dataTransfer ? e.dataTransfer.files : [])
                .filter(f => f.type && f.type.startsWith("image/"));
            for (const file of files) {
                await addPendingImageFile(file);
            }
        });
    }

    if (imageLightbox) {
        imageLightbox.addEventListener("click", closeLightbox);
        document.addEventListener("keydown", (e) => {
            if (e.key === "Escape" && !imageLightbox.classList.contains("hidden")) {
                closeLightbox();
            }
        });
    }
}

function addPendingImageFile(file) {
    return new Promise((resolve) => {
        if (!file || !file.type.startsWith("image/")) {
            resolve();
            return;
        }
        if (pendingImages.length >= 4) {
            alert("Mỗi lượt chỉ đính kèm tối đa 4 ảnh.");
            resolve();
            return;
        }
        const reader = new FileReader();
        reader.onload = () => {
            if (typeof reader.result === "string") {
                pendingImages.push({ dataUrl: reader.result });
                renderImagePreviews();
                updateSendButtonState();
            }
            resolve();
        };
        reader.onerror = () => resolve();
        reader.readAsDataURL(file);
    });
}

function renderImagePreviews() {
    if (!imagePreviewStrip) return;
    imagePreviewStrip.innerHTML = "";
    if (pendingImages.length === 0) {
        imagePreviewStrip.classList.add("hidden");
        return;
    }
    imagePreviewStrip.classList.remove("hidden");
    pendingImages.forEach((item, idx) => {
        const wrap = document.createElement("div");
        wrap.className = "preview-thumb-wrap";

        const img = document.createElement("img");
        img.className = "preview-thumb";
        img.src = item.dataUrl;
        img.alt = `Ảnh ${idx + 1}`;
        img.addEventListener("click", () => openLightbox(item.dataUrl));

        const rmBtn = document.createElement("button");
        rmBtn.type = "button";
        rmBtn.className = "preview-remove-btn";
        rmBtn.textContent = "✕";
        rmBtn.title = "Gỡ ảnh này";
        rmBtn.addEventListener("click", () => {
            pendingImages.splice(idx, 1);
            renderImagePreviews();
            updateSendButtonState();
        });

        wrap.appendChild(img);
        wrap.appendChild(rmBtn);
        imagePreviewStrip.appendChild(wrap);
    });
}

function openLightbox(src) {
    if (!imageLightbox || !lightboxImg) return;
    lightboxImg.src = src;
    imageLightbox.classList.remove("hidden");
}

function closeLightbox() {
    if (!imageLightbox || !lightboxImg) return;
    imageLightbox.classList.add("hidden");
    lightboxImg.src = "";
}
