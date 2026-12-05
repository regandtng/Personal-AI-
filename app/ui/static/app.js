let currentSessionId = null;
let isGenerating = false;

// DOM Elements
const sessionListEl = document.getElementById("session-list");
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
const btnAutoTts = document.getElementById("btn-auto-tts");
const btnMic = document.getElementById("btn-mic");
const welcomeCard = document.getElementById("welcome-card");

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
    setupInputAutoResize();
    setupSidebarTabs();
    setupVoiceControls();
    await checkSystemStatus();
    await loadModels();
    await loadSessions();
    await loadMemories();
    
    // Poll system status every 4 seconds
    setInterval(checkSystemStatus, 4000);
});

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

// Load and Render Memories
async function loadMemories() {
    try {
        const res = await fetch("/api/memories");
        const data = await res.json();
        memCountEl.textContent = data.memories ? data.memories.length : 0;
        memoryListEl.innerHTML = "";

        if (data.memories && data.memories.length > 0) {
            data.memories.forEach(m => {
                const card = document.createElement("div");
                card.className = "memory-card";

                const catLabels = {
                    user_profile: "Hồ sơ",
                    preference: "Sở thích",
                    project: "Dự án",
                    fact: "Ghi chú"
                };

                card.innerHTML = `
                    <div class="memory-top-row">
                        <span class="memory-badge ${m.category}">${catLabels[m.category] || m.category}</span>
                        <button class="btn-del-memory" title="Xóa ký ức này">✕</button>
                    </div>
                    <div class="memory-content-text">${m.content}</div>
                `;

                card.querySelector(".btn-del-memory").addEventListener("click", async (e) => {
                    e.stopPropagation();
                    if (confirm("Bạn có chắc muốn xóa ký ức này?")) {
                        await fetch(`/api/memories/${m.id}`, { method: "DELETE" });
                        await loadMemories();
                    }
                });

                memoryListEl.appendChild(card);
            });
        } else {
            memoryListEl.innerHTML = `<div style="font-size: 11.5px; color: var(--text-muted); text-align: center; padding: 24px 8px; line-height: 1.5;">Chưa có ký ức nào.<br>Hãy nói với AI:<br><em>"Hãy nhớ rằng tôi thích..."</em></div>`;
        }
    } catch (e) {
        console.error("Failed to load memories", e);
    }
}

// Auto-expand textarea & toggle send button
function setupInputAutoResize() {
    chatInput.addEventListener("input", () => {
        chatInput.style.height = "auto";
        chatInput.style.height = Math.min(chatInput.scrollHeight, 160) + "px";
        btnSend.disabled = !chatInput.value.trim() || isGenerating;
    });

    chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            if (!isGenerating && chatInput.value.trim()) {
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
        const res = await fetch("/api/sessions");
        const data = await res.json();
        sessionListEl.innerHTML = "";

        if (data.sessions && data.sessions.length > 0) {
            data.sessions.forEach(sess => {
                renderSessionItem(sess);
            });

            // Select the most recent session if none selected
            if (!currentSessionId) {
                selectSession(data.sessions[0].id);
            }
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

    item.appendChild(titleSpan);
    item.appendChild(delBtn);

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

// Select Session & Load History
async function selectSession(sessionId) {
    currentSessionId = sessionId;

    // Update active highlight in sidebar
    document.querySelectorAll(".session-item").forEach(el => {
        el.classList.toggle("active", el.dataset.id === sessionId);
    });

    // Clear chat area
    chatMessagesEl.innerHTML = "";

    try {
        const res = await fetch(`/api/sessions/${sessionId}/messages`);
        const data = await res.json();

        if (data.messages && data.messages.length > 0) {
            data.messages.forEach(msg => {
                appendMessageBubble(msg.role, msg.content, {
                    model: msg.model,
                    duration_ms: msg.duration_ms
                });
            });
        } else {
            // Show welcome card
            chatMessagesEl.appendChild(welcomeCard);
        }
        scrollToBottom();
    } catch (err) {
        console.error("Error loading messages:", err);
    }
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
    // Hide welcome card if present
    if (welcomeCard.parentElement) {
        welcomeCard.remove();
    }

    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    bubble.textContent = content;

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
    chatMessagesEl.appendChild(row);
    scrollToBottom();
    return bubble;
}

function scrollToBottom() {
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
}

// Handle Chat Form Submit
chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = chatInput.value.trim();
    if (!message || isGenerating) return;

    if (!currentSessionId) {
        await createNewSession();
    }

    if (autoTtsEnabled) {
        unlockAudioElement();
    }

    // Append User Message
    appendMessageBubble("user", message);
    chatInput.value = "";
    chatInput.style.height = "auto";
    
    // Create empty Assistant bubble for streaming
    const assistantBubble = appendMessageBubble("assistant", "");
    isGenerating = true;
    btnSend.disabled = true;

    try {
        const response = await fetch("/api/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                session_id: currentSessionId,
                message: message,
                model: modelSelect.value
            })
        });

        if (!response.ok) {
            throw new Error(`HTTP error ${response.status}`);
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let sseBuffer = "";
        let fullText = "";
        let lastTtsBtn = null;
        let autoTtsTriggered = false;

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
                            assistantBubble.textContent = fullText;
                            scrollToBottom();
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
                            assistantBubble.prepend(warnEl);
                        } else if (payload.type === "error") {
                            assistantBubble.textContent = "⚠️ " + payload.content;
                            assistantBubble.style.color = "var(--danger)";
                        } else if (payload.type === "done") {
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

        if (autoTtsEnabled && fullText && !autoTtsTriggered) {
            autoTtsTriggered = true;
            playTTS(fullText, lastTtsBtn);
        }

        // Refresh sessions list to update timestamp & title
        await loadSessions();

    } catch (err) {
        assistantBubble.textContent = "⚠️ Đã xảy ra lỗi kết nối: " + err.message;
        assistantBubble.style.color = "var(--danger)";
    } finally {
        isGenerating = false;
        btnSend.disabled = !chatInput.value.trim();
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
