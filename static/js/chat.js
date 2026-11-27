(() => {
  const { defaultModel, defaultSystemPrompt } = document.body.dataset;

  const appShell = document.querySelector(".app-shell");
  const statusPill = document.getElementById("status-pill");
  const statusText = document.getElementById("status-text");
  const offlineHint = document.getElementById("offline-hint");
  const modelSelect = document.getElementById("model-select");
  const manageModelsBtn = document.getElementById("manage-models-btn");
  const modelsModal = document.getElementById("models-modal");
  const closeModelsModalBtn = document.getElementById("close-models-modal-btn");
  const pullModelForm = document.getElementById("pull-model-form");
  const pullModelInput = document.getElementById("pull-model-input");
  const pullModelBtn = document.getElementById("pull-model-btn");
  const pullStatus = document.getElementById("pull-status");
  const pullStatusText = document.getElementById("pull-status-text");
  const pullStatusPct = document.getElementById("pull-status-pct");
  const pullProgressBar = document.getElementById("pull-progress-bar");
  const installedModelsList = document.getElementById("installed-models-list");
  const recommendedModelsList = document.getElementById("recommended-models-list");

  const compareToggleBtn = document.getElementById("compare-toggle-btn");
  const compareBar = document.getElementById("compare-bar");
  const compareModelsList = document.getElementById("compare-models-list");
  const streamToggleBtn = document.getElementById("stream-toggle-btn");

  const toggleSystemBtn = document.getElementById("toggle-system-btn");
  const systemPanel = document.getElementById("system-panel");
  const systemPromptInput = document.getElementById("system-prompt-input");
  const resetSystemBtn = document.getElementById("reset-system-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const chatContainer = document.getElementById("chat-container");
  const chatMessages = document.getElementById("chat-messages");
  const scrollBottomBtn = document.getElementById("scroll-bottom-btn");
  const welcomeState = document.getElementById("welcome-state");
  const chatForm = document.getElementById("chat-form");
  const promptInput = document.getElementById("prompt-input");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");

  const docsToolbar = document.getElementById("docs-toolbar");
  const docUploadStatus = document.getElementById("doc-upload-status");
  const activeDocsList = document.getElementById("active-docs-list");
  const docFileInput = document.getElementById("doc-file-input");
  const attachDocBtn = document.getElementById("attach-doc-btn");

  const ragBtn = document.getElementById("rag-btn");
  const ragModal = document.getElementById("rag-modal");
  const closeRagModalBtn = document.getElementById("close-rag-modal-btn");
  const ragStatDocs = document.getElementById("rag-stat-docs");
  const ragStatChunks = document.getElementById("rag-stat-chunks");
  const ragStatEmbedded = document.getElementById("rag-stat-embedded");
  const ragEmbedModelName = document.getElementById("rag-embed-model-name");
  const ragReindexBtn = document.getElementById("rag-reindex-btn");
  const ragActionStatus = document.getElementById("rag-action-status");
  const ragSearchForm = document.getElementById("rag-search-form");
  const ragSearchInput = document.getElementById("rag-search-input");
  const ragSearchResults = document.getElementById("rag-search-results");

  const sidebarToggleBtn = document.getElementById("sidebar-toggle-btn");
  const chatSidebar = document.getElementById("chat-sidebar");
  const sidebarNewBtn = document.getElementById("sidebar-new-btn");
  const chatHistoryList = document.getElementById("chat-history-list");

  let activeConversationId = null;
  const messages = [];
  let modelDetails = [];
  let recommendedModels = [];
  let uploadedDocs = [];
  const selectedDocIds = new Set();
  let compareMode = false;
  let streamEnabled = true;
  let isGenerating = false;
  let isPulling = false;
  let activeAbortControllers = [];

  function escapeHtml(text) {
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatInline(text) {
    const inlineCodes = [];
    let output = text.replace(/`([^`\n]+)`/g, (_, code) => {
      const token = `@@INLINECODE_${inlineCodes.length}@@`;
      inlineCodes.push(`<code>${code}</code>`);
      return token;
    });

    output = output.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    output = output.replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

    inlineCodes.forEach((html, idx) => {
      output = output.replace(`@@INLINECODE_${idx}@@`, html);
    });
    return output;
  }

  function formatMarkdown(rawText) {
    const escaped = escapeHtml(rawText);
    const codeBlocks = [];

    const withPlaceholders = escaped.replace(
      /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g,
      (_, lang, code) => {
        const label = lang || "code";
        const blockHtml =
          `<div class="code-block">` +
          `<div class="code-header"><span>${label}</span>` +
          `<button type="button" class="copy-code-btn">Copy</button></div>` +
          `<pre><code>${code.replace(/\n$/, "")}</code></pre>` +
          `</div>`;
        const token = `@@CODEBLOCK_${codeBlocks.length}@@`;
        codeBlocks.push(blockHtml);
        return token;
      }
    );

    const lines = withPlaceholders.split("\n");
    const htmlParts = [];
    let inList = false;

    for (const line of lines) {
      const codeMatch = line.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        if (inList) {
          htmlParts.push("</ul>");
          inList = false;
        }
        htmlParts.push(codeBlocks[Number(codeMatch[1])]);
        continue;
      }

      const listMatch = line.match(/^\s*[-*]\s+(.*)$/);
      if (listMatch) {
        if (!inList) {
          htmlParts.push("<ul>");
          inList = true;
        }
        htmlParts.push(`<li>${formatInline(listMatch[1])}</li>`);
        continue;
      }

      if (inList) {
        htmlParts.push("</ul>");
        inList = false;
      }

      if (line.trim() === "") {
        continue;
      }

      htmlParts.push(`<p>${formatInline(line)}</p>`);
    }

    if (inList) {
      htmlParts.push("</ul>");
    }

    let finalHtml = htmlParts.join("");
    codeBlocks.forEach((blockHtml, idx) => {
      finalHtml = finalHtml.replace(`@@CODEBLOCK_${idx}@@`, blockHtml);
    });
    return finalHtml || "<p></p>";
  }

  function isNearBottom() {
    return chatContainer.scrollHeight - chatContainer.scrollTop - chatContainer.clientHeight < 90;
  }

  function scrollToBottom(force = false) {
    if (force || isNearBottom()) {
      chatContainer.scrollTop = chatContainer.scrollHeight;
      scrollBottomBtn.hidden = true;
    } else {
      scrollBottomBtn.hidden = false;
    }
  }

  function setGeneratingState(active) {
    isGenerating = active;
    sendBtn.hidden = active;
    sendBtn.disabled = active;
    stopBtn.hidden = !active;
    promptInput.disabled = active;
    newChatBtn.disabled = active;
  }

  function autoResizeTextarea() {
    promptInput.style.height = "auto";
    promptInput.style.height = `${Math.min(promptInput.scrollHeight, 180)}px`;
  }

  function formatModelOptionLabel(model) {
    const parts = [model.parameter_size, model.size_label].filter(Boolean);
    return parts.length > 0 ? `${model.name} (${parts.join(" · ")})` : model.name;
  }

  function formatStatsText(stats) {
    if (!stats) {
      return "";
    }
    const parts = [];
    if (typeof stats.eval_count === "number") {
      parts.push(`${stats.eval_count} tok`);
    }
    if (typeof stats.tokens_per_sec === "number") {
      parts.push(`${stats.tokens_per_sec} tok/s`);
    }
    if (typeof stats.duration_sec === "number") {
      parts.push(`${stats.duration_sec}s`);
    }
    return parts.join(" · ");
  }

  function renderSources(containerEl, sources) {
    if (!containerEl || !Array.isArray(sources) || sources.length === 0) {
      return;
    }
    containerEl.innerHTML = "";
    containerEl.hidden = false;

    const pills = document.createElement("div");
    pills.className = "sources-pills";

    const excerptBox = document.createElement("div");
    excerptBox.className = "source-excerpt";
    excerptBox.hidden = true;

    sources.forEach((src) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "source-pill";
      btn.textContent = `${src.filename} · p. ${src.page_number}`;
      btn.addEventListener("click", () => {
        const current = btn.dataset.open === "true";
        pills.querySelectorAll(".source-pill").forEach((b) => {
          b.dataset.open = "false";
        });
        if (current) {
          excerptBox.hidden = true;
        } else {
          btn.dataset.open = "true";
          excerptBox.textContent = `[${src.filename}, p. ${src.page_number}]\n${src.excerpt}`;
          excerptBox.hidden = false;
        }
      });
      pills.appendChild(btn);
    });

    containerEl.appendChild(pills);
    containerEl.appendChild(excerptBox);
  }

  function createMessageRow(role, initialText = "", modelName = "") {
    const row = document.createElement("div");
    row.className = `message-row ${role}`;

    if (role === "user") {
      const bubble = document.createElement("div");
      bubble.className = "message-bubble";
      bubble.textContent = initialText;
      row.appendChild(bubble);
      chatMessages.appendChild(row);
      scrollToBottom(true);
      return { bubble, statsEl: null, sourcesEl: null };
    }

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = "N";
    row.appendChild(avatar);

    const col = document.createElement("div");
    col.className = "message-content-col";

    const metaRow = document.createElement("div");
    metaRow.className = "message-meta-row";

    if (modelName) {
      const meta = document.createElement("span");
      meta.className = "message-model-tag";
      meta.textContent = modelName;
      metaRow.appendChild(meta);
    }

    const statsEl = document.createElement("span");
    statsEl.className = "message-stream-stats is-live";
    statsEl.textContent = streamEnabled ? "Streaming..." : "Generating...";
    metaRow.appendChild(statsEl);
    col.appendChild(metaRow);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";
    if (initialText) {
      bubble.innerHTML = formatMarkdown(initialText);
    } else {
      bubble.innerHTML =
        '<span class="typing-dots" aria-label="Generating response"><span></span><span></span><span></span></span>';
    }

    const sourcesEl = document.createElement("div");
    sourcesEl.className = "message-sources";
    sourcesEl.hidden = true;

    col.appendChild(bubble);
    col.appendChild(sourcesEl);
    row.appendChild(col);
    chatMessages.appendChild(row);
    scrollToBottom(true);
    return { bubble, statsEl, sourcesEl };
  }

  function setDocStatus(message, isError = false) {
    if (!message) {
      docUploadStatus.hidden = true;
      docUploadStatus.textContent = "";
      docUploadStatus.classList.remove("is-error");
      return;
    }
    docsToolbar.hidden = false;
    docUploadStatus.hidden = false;
    docUploadStatus.textContent = message;
    docUploadStatus.classList.toggle("is-error", isError);
  }

  function renderDocumentsBar() {
    activeDocsList.innerHTML = "";
    const hasDocs = uploadedDocs.length > 0;
    docsToolbar.hidden = !hasDocs && docUploadStatus.hidden;

    for (const doc of uploadedDocs) {
      const chip = document.createElement("div");
      chip.className = "doc-chip";

      const label = document.createElement("label");
      label.className = "doc-chip-toggle";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = selectedDocIds.has(doc.id);
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          selectedDocIds.add(doc.id);
        } else {
          selectedDocIds.delete(doc.id);
        }
      });

      const nameSpan = document.createElement("span");
      nameSpan.textContent = doc.filename;

      const metaSpan = document.createElement("span");
      metaSpan.className = "doc-chip-meta";
      metaSpan.textContent = doc.file_type === "pdf" ? `(${doc.page_count}p)` : `(${doc.file_type})`;

      label.appendChild(checkbox);
      label.appendChild(nameSpan);
      label.appendChild(metaSpan);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-chip-delete";
      delBtn.title = `Remove ${doc.filename}`;
      delBtn.setAttribute("aria-label", `Remove ${doc.filename}`);
      delBtn.textContent = "×";
      delBtn.addEventListener("click", () => deleteDocument(doc.id));

      chip.appendChild(label);
      chip.appendChild(delBtn);
      activeDocsList.appendChild(chip);
    }
  }

  async function loadDocuments() {
    try {
      const res = await fetch("/api/documents");
      if (res.status === 401) {
        return;
      }
      const data = await res.json();
      uploadedDocs = Array.isArray(data.documents) ? data.documents : [];
      const validIds = new Set(uploadedDocs.map((d) => d.id));
      for (const id of Array.from(selectedDocIds)) {
        if (!validIds.has(id)) {
          selectedDocIds.delete(id);
        }
      }
      uploadedDocs.forEach((d) => {
        if (!selectedDocIds.has(d.id) && selectedDocIds.size === 0) {
          selectedDocIds.add(d.id);
        }
      });
      renderDocumentsBar();
    } catch {
      // Ignore transient load error
    }
  }

  async function uploadDocumentFile(file) {
    if (!file) {
      return;
    }
    setDocStatus(`Uploading ${file.name}...`);
    attachDocBtn.disabled = true;

    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch("/api/documents", {
        method: "POST",
        body: formData,
      });

      if (res.status === 401) {
        window.location.href = "/login";
        return;
      }

      const data = await res.json();
      if (!res.ok) {
        setDocStatus(data.error || "Upload failed.", true);
        return;
      }

      if (data.document) {
        uploadedDocs.unshift(data.document);
        selectedDocIds.add(data.document.id);
      }
      setDocStatus(`Indexed ${file.name} (${data.document.chunk_count} chunks)`);
      renderDocumentsBar();
      setTimeout(() => setDocStatus(""), 3000);
    } catch (err) {
      setDocStatus(err.message || "Failed to upload file.", true);
    } finally {
      attachDocBtn.disabled = false;
      docFileInput.value = "";
    }
  }

  async function deleteDocument(docId) {
    try {
      const res = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
      if (res.ok) {
        uploadedDocs = uploadedDocs.filter((d) => d.id !== docId);
        selectedDocIds.delete(docId);
        renderDocumentsBar();
      }
    } catch {
      setDocStatus("Could not delete document.", true);
    }
  }

  function renderCompareChoices() {
    const previouslyChecked = new Set(
      Array.from(compareModelsList.querySelectorAll("input:checked")).map((el) => el.value)
    );
    compareModelsList.innerHTML = "";

    const names = modelDetails.length > 0
      ? modelDetails.map((m) => m.name)
      : [modelSelect.value || defaultModel];

    names.forEach((name, idx) => {
      const label = document.createElement("label");
      label.className = "compare-chip";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.value = name;
      checkbox.checked = previouslyChecked.size > 0 ? previouslyChecked.has(name) : idx < 2;

      const text = document.createElement("span");
      text.textContent = name;

      label.appendChild(checkbox);
      label.appendChild(text);
      compareModelsList.appendChild(label);
    });
  }

  function renderModelsModalLists() {
    installedModelsList.innerHTML = "";
    const activeModel = modelSelect.value || defaultModel;

    if (modelDetails.length === 0) {
      const empty = document.createElement("p");
      empty.className = "modal-subtitle";
      empty.textContent = "No installed models found. Pull a model above to get started.";
      installedModelsList.appendChild(empty);
    } else {
      for (const model of modelDetails) {
        const item = document.createElement("div");
        item.className = "model-item";

        const info = document.createElement("div");
        info.className = "model-item-info";

        const nameEl = document.createElement("div");
        nameEl.className = "model-item-name";
        nameEl.textContent = model.name;

        const metaParts = [model.family, model.parameter_size, model.quantization, model.size_label].filter(Boolean);
        const metaEl = document.createElement("div");
        metaEl.className = "model-item-meta";
        metaEl.textContent = metaParts.join(" · ") || "Local Ollama model";

        info.appendChild(nameEl);
        info.appendChild(metaEl);

        const actionBtn = document.createElement("button");
        actionBtn.type = "button";
        const isActive = model.name === activeModel;
        actionBtn.className = isActive ? "btn btn-secondary" : "btn btn-primary";
        actionBtn.textContent = isActive ? "Selected" : "Use";
        actionBtn.disabled = isActive;
        actionBtn.addEventListener("click", async () => {
          modelSelect.value = model.name;
          await savePreferredModel(model.name);
          renderModelsModalLists();
        });

        item.appendChild(info);
        item.appendChild(actionBtn);
        installedModelsList.appendChild(item);
      }
    }

    recommendedModelsList.innerHTML = "";
    for (const rec of recommendedModels) {
      const item = document.createElement("div");
      item.className = "model-item";

      const info = document.createElement("div");
      info.className = "model-item-info";

      const nameEl = document.createElement("div");
      nameEl.className = "model-item-name";
      nameEl.textContent = rec.name;

      const descEl = document.createElement("div");
      descEl.className = "model-item-meta";
      descEl.textContent = rec.description;

      info.appendChild(nameEl);
      info.appendChild(descEl);

      if (rec.installed) {
        const badge = document.createElement("span");
        badge.className = "model-pill-installed";
        badge.textContent = "Installed";
        item.appendChild(info);
        item.appendChild(badge);
      } else {
        const pullBtn = document.createElement("button");
        pullBtn.type = "button";
        pullBtn.className = "btn btn-secondary";
        pullBtn.textContent = "Pull";
        pullBtn.disabled = isPulling;
        pullBtn.addEventListener("click", () => pullModel(rec.name));
        item.appendChild(info);
        item.appendChild(pullBtn);
      }

      recommendedModelsList.appendChild(item);
    }
  }

  async function loadConversations() {
    try {
      const res = await fetch("/api/conversations");
      if (res.status === 401) return;
      const data = await res.json();
      if (!Array.isArray(data.conversations)) return;
      chatHistoryList.innerHTML = "";
      if (data.conversations.length === 0) {
        chatHistoryList.innerHTML = '<span class="dash-conv-meta" style="padding:10px;">No saved chats</span>';
        return;
      }
      data.conversations.forEach((c) => {
        const item = document.createElement("div");
        item.className = `history-item ${activeConversationId === c.id ? "is-active" : ""}`;

        const title = document.createElement("span");
        title.className = "history-item-title";
        title.textContent = c.title;
        title.title = c.title;
        title.addEventListener("click", () => switchConversation(c.id));

        const del = document.createElement("button");
        del.type = "button";
        del.className = "history-item-del";
        del.textContent = "×";
        del.title = "Delete chat";
        del.addEventListener("click", async (e) => {
          e.stopPropagation();
          await fetch(`/api/conversations/${c.id}`, { method: "DELETE" });
          if (activeConversationId === c.id) {
            startNewConversation();
          } else {
            loadConversations();
          }
        });

        item.appendChild(title);
        item.appendChild(del);
        chatHistoryList.appendChild(item);
      });
    } catch {
      // Non-blocking
    }
  }

  async function switchConversation(convId) {
    try {
      const res = await fetch(`/api/conversations/${convId}`);
      if (!res.ok) return;
      const data = await res.json();
      const conv = data.conversation;
      if (!conv) return;

      activeConversationId = conv.id;
      messages.length = 0;
      chatMessages.querySelectorAll(".message-row").forEach((r) => r.remove());
      welcomeState.hidden = true;

      if (Array.isArray(conv.messages)) {
        conv.messages.forEach((m) => {
          messages.push({ role: m.role, content: m.content });
          const rowInfo = createMessageRow(m.role, m.content, m.model || "");
          if (m.sources && rowInfo.sourcesEl) {
            renderSources(rowInfo.sourcesEl, m.sources);
          }
          if (m.stats && rowInfo.statsEl) {
            rowInfo.statsEl.classList.remove("is-live");
            rowInfo.statsEl.textContent = formatStatsText(m.stats);
          }
        });
      }

      loadConversations();
      scrollToBottom(true);
    } catch {
      // Non-blocking
    }
  }

  async function startNewConversation() {
    activeConversationId = null;
    resetChat();
    loadConversations();
  }

  async function savePreferredModel(modelName) {
    try {
      await fetch("/api/auth/preferences", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preferred_model: modelName }),
      });
    } catch {
      // Non-blocking preference persistence
    }
  }

  async function refreshHealthAndModels() {
    statusPill.className = "status-pill status-checking";
    statusText.textContent = "Checking Ollama...";

    try {
      const response = await fetch("/api/health");
      const data = await response.json();

      if (data.ollama_connected) {
        statusPill.className = "status-pill status-online";
        statusText.textContent = "Ollama Connected";
        offlineHint.hidden = true;
      } else {
        statusPill.className = "status-pill status-offline";
        statusText.textContent = "Ollama Offline";
        offlineHint.hidden = false;
      }

      modelDetails = Array.isArray(data.model_details) ? data.model_details : [];
      recommendedModels = Array.isArray(data.recommended_models) ? data.recommended_models : [];

      const availableNames = modelDetails.length > 0
        ? modelDetails.map((m) => m.name)
        : (Array.isArray(data.models) ? data.models : []);

      const preferred = data.default_model || defaultModel;
      const previous = modelSelect.value || preferred;
      modelSelect.innerHTML = "";

      if (modelDetails.length > 0) {
        for (const model of modelDetails) {
          const option = document.createElement("option");
          option.value = model.name;
          option.textContent = formatModelOptionLabel(model);
          modelSelect.appendChild(option);
        }
      } else {
        const fallbackList = availableNames.length > 0 ? availableNames : [preferred];
        for (const name of fallbackList) {
          const option = document.createElement("option");
          option.value = name;
          option.textContent = name;
          modelSelect.appendChild(option);
        }
      }

      if (availableNames.includes(previous)) {
        modelSelect.value = previous;
      } else if (availableNames.includes(preferred)) {
        modelSelect.value = preferred;
      } else if (availableNames.includes(`${preferred}:latest`)) {
        modelSelect.value = `${preferred}:latest`;
      }

      renderCompareChoices();
      renderModelsModalLists();
    } catch {
      statusPill.className = "status-pill status-offline";
      statusText.textContent = "Server Error";
      offlineHint.hidden = false;
    }
  }

  async function streamSingleModel({ modelName, requestMessages, targetEl, statsEl, sourcesEl, controller, useStream, onError }) {
    const startedAt = performance.now();
    let framePending = false;
    let fullText = "";
    let chunkCount = 0;

    function flushRender(isFinal = false) {
      framePending = false;
      targetEl.innerHTML = formatMarkdown(fullText);
      if (!isFinal) {
        targetEl.classList.add("is-streaming");
      } else {
        targetEl.classList.remove("is-streaming");
      }
      scrollToBottom();
    }

    function scheduleRender() {
      if (framePending) {
        return;
      }
      framePending = true;
      requestAnimationFrame(() => flushRender(false));
    }

    const activeDocIds = Array.from(selectedDocIds);

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          model: modelName,
          system_prompt: systemPromptInput.value,
          messages: requestMessages,
          document_ids: activeDocIds,
          conversation_id: activeConversationId,
          include_assistant_context: true,
          stream: useStream,
        }),
      });

      if (response.status === 401) {
        window.location.href = "/login";
        return "";
      }

      if (!response.ok) {
        let errorMessage = `Request failed (${response.status})`;
        try {
          const errPayload = await response.json();
          if (errPayload && errPayload.error) {
            errorMessage = errPayload.error;
          }
        } catch {
          // Keep default error message
        }
        onError(errorMessage);
        return "";
      }

      if (!useStream) {
        const data = await response.json();
        fullText = data.message?.content || "";
        flushRender(true);
        if (statsEl) {
          statsEl.classList.remove("is-live");
          statsEl.textContent = formatStatsText(data.stats) || `${((performance.now() - startedAt) / 1000).toFixed(2)}s`;
        }
        if (data.conversation_id) {
          activeConversationId = data.conversation_id;
          loadConversations();
        }
        renderSources(sourcesEl, data.sources);
        return fullText;
      }

      if (!response.body) {
        throw new Error("Streaming response body is unavailable.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalStats = null;
      let finalSources = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const eventChunk of events) {
          const dataLine = eventChunk
            .split("\n")
            .find((line) => line.startsWith("data: "));
          if (!dataLine) {
            continue;
          }

          const payload = JSON.parse(dataLine.slice(6));
          if (payload.error) {
            targetEl.classList.remove("is-streaming");
            onError(payload.error);
            return "";
          }

          if (payload.content) {
            fullText += payload.content;
            chunkCount += 1;
            scheduleRender();
            if (statsEl) {
              const elapsed = Math.max((performance.now() - startedAt) / 1000, 0.1);
              statsEl.textContent = `Streaming · ${chunkCount} chunks · ${elapsed.toFixed(1)}s`;
            }
          }

          if (payload.done) {
            if (payload.stats) {
              finalStats = payload.stats;
            }
            if (payload.sources) {
              finalSources = payload.sources;
            }
            if (payload.conversation_id) {
              activeConversationId = payload.conversation_id;
              loadConversations();
            }
          }
        }
      }

      if (fullText) {
        flushRender(true);
      } else {
        targetEl.classList.remove("is-streaming");
      }

      if (statsEl) {
        statsEl.classList.remove("is-live");
        const formatted = formatStatsText(finalStats);
        if (formatted) {
          statsEl.textContent = formatted;
        } else {
          const elapsed = ((performance.now() - startedAt) / 1000).toFixed(2);
          statsEl.textContent = `${elapsed}s`;
        }
      }
      renderSources(sourcesEl, finalSources);

      return fullText;
    } catch (err) {
      targetEl.classList.remove("is-streaming");
      if (err.name === "AbortError") {
        if (statsEl) {
          statsEl.classList.remove("is-live");
          statsEl.textContent = "Stopped";
        }
        throw err;
      }
      onError(err.message || "Failed to connect to Flask backend.");
      return "";
    }
  }

  async function sendCompareMessage(selectedModels, requestMessages) {
    const row = document.createElement("div");
    row.className = "message-row";
    const grid = document.createElement("div");
    grid.className = "compare-grid";
    row.appendChild(grid);
    chatMessages.appendChild(row);

    const jobs = selectedModels.map((modelName) => {
      const card = document.createElement("div");
      card.className = "compare-card";

      const header = document.createElement("div");
      header.className = "compare-card-header";

      const title = document.createElement("span");
      title.className = "compare-card-title";
      title.textContent = modelName;

      const useBtn = document.createElement("button");
      useBtn.type = "button";
      useBtn.className = "btn btn-secondary use-compare-btn";
      useBtn.textContent = "Continue with this";
      useBtn.disabled = true;

      header.appendChild(title);
      header.appendChild(useBtn);

      const body = document.createElement("div");
      body.className = "compare-card-body";
      body.innerHTML =
        '<span class="typing-dots" aria-label="Generating response"><span></span><span></span><span></span></span>';

      card.appendChild(header);
      card.appendChild(body);
      grid.appendChild(card);

      const controller = new AbortController();
      activeAbortControllers.push(controller);

      return streamSingleModel({
        modelName,
        requestMessages,
        targetEl: body,
        statsEl: null,
        sourcesEl: null,
        controller,
        useStream: streamEnabled,
        onError: (msg) => {
          body.classList.add("is-error");
          body.textContent = msg;
        },
      })
        .then((resultText) => {
          if (resultText.trim()) {
            useBtn.disabled = false;
            useBtn.addEventListener("click", async () => {
              grid.querySelectorAll(".compare-card").forEach((c) => c.classList.remove("is-adopted"));
              card.classList.add("is-adopted");
              messages.push({ role: "assistant", content: resultText });
              modelSelect.value = modelName;
              await savePreferredModel(modelName);
              useBtn.textContent = "Selected";
              useBtn.disabled = true;
            });
          } else if (!body.classList.contains("is-error")) {
            body.textContent = "(Empty response from model)";
          }
        })
        .catch((err) => {
          if (err.name === "AbortError" && !body.textContent.trim()) {
            body.textContent = "[Generation stopped]";
          }
        });
    });

    scrollToBottom(true);
    await Promise.allSettled(jobs);
  }

  async function sendMessage(rawPrompt) {
    const text = rawPrompt.trim();
    if (!text || isGenerating) {
      return;
    }

    welcomeState.hidden = true;
    messages.push({ role: "user", content: text });
    createMessageRow("user", text);

    promptInput.value = "";
    autoResizeTextarea();

    const selectedCompareModels = Array.from(
      compareModelsList.querySelectorAll("input:checked")
    ).map((el) => el.value);

    setGeneratingState(true);
    activeAbortControllers = [];

    try {
      if (compareMode && selectedCompareModels.length >= 2) {
        await sendCompareMessage(selectedCompareModels, messages);
        return;
      }

      const activeModel = modelSelect.value || defaultModel;
      const { bubble: assistantBubble, statsEl, sourcesEl } = createMessageRow("assistant", "", activeModel);
      const controller = new AbortController();
      activeAbortControllers = [controller];

      let hadError = false;
      let assistantText = "";
      try {
        assistantText = await streamSingleModel({
          modelName: activeModel,
          requestMessages: messages,
          targetEl: assistantBubble,
          statsEl,
          sourcesEl,
          controller,
          useStream: streamEnabled,
          onError: (msg) => {
            hadError = true;
            assistantBubble.classList.add("is-error");
            assistantBubble.textContent = msg;
            if (statsEl) {
              statsEl.classList.remove("is-live");
              statsEl.textContent = "Error";
            }
          },
        });
      } catch (err) {
        if (err.name === "AbortError") {
          assistantText = assistantBubble.textContent || "";
          if (!assistantText.trim()) {
            assistantBubble.textContent = "[Generation stopped]";
          }
        }
      }

      if (!hadError && assistantText.trim()) {
        messages.push({ role: "assistant", content: assistantText });
      } else if (!hadError && !assistantBubble.textContent.trim()) {
        assistantBubble.textContent = "(Empty response from model)";
      }
    } finally {
      activeAbortControllers = [];
      setGeneratingState(false);
      promptInput.focus();
    }
  }

  async function pullModel(modelName) {
    const cleanName = modelName.trim();
    if (!cleanName || isPulling) {
      return;
    }

    isPulling = true;
    pullModelBtn.disabled = true;
    pullStatus.hidden = false;
    pullStatusText.textContent = `Pulling ${cleanName}...`;
    pullStatusPct.textContent = "";
    pullProgressBar.style.width = "0%";
    renderModelsModalLists();

    try {
      const response = await fetch("/api/models/pull", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: cleanName }),
      });

      if (response.status === 401) {
        window.location.href = "/login";
        return;
      }

      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        pullStatusText.textContent = err.error || `Failed to pull ${cleanName}`;
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const chunk of events) {
          const line = chunk.split("\n").find((l) => l.startsWith("data: "));
          if (!line) {
            continue;
          }
          const payload = JSON.parse(line.slice(6));
          if (payload.error) {
            pullStatusText.textContent = payload.error;
            return;
          }
          pullStatusText.textContent = payload.status || `Pulling ${cleanName}...`;
          if (typeof payload.percent === "number") {
            pullStatusPct.textContent = `${payload.percent}%`;
            pullProgressBar.style.width = `${payload.percent}%`;
          }
          if (payload.done) {
            pullStatusPct.textContent = "100%";
            pullProgressBar.style.width = "100%";
          }
        }
      }

      pullModelInput.value = "";
      await refreshHealthAndModels();
    } catch (err) {
      pullStatusText.textContent = err.message || "Error pulling model.";
    } finally {
      isPulling = false;
      pullModelBtn.disabled = false;
      renderModelsModalLists();
    }
  }

  function resetChat() {
    if (isGenerating) {
      return;
    }
    messages.length = 0;
    const rows = chatMessages.querySelectorAll(".message-row");
    rows.forEach((row) => row.remove());
    welcomeState.hidden = false;
    scrollBottomBtn.hidden = true;
    promptInput.focus();
  }

  chatContainer.addEventListener("scroll", () => {
    if (isNearBottom()) {
      scrollBottomBtn.hidden = true;
    }
  });

  scrollBottomBtn.addEventListener("click", () => scrollToBottom(true));

  attachDocBtn.addEventListener("click", () => docFileInput.click());
  docFileInput.addEventListener("change", () => {
    if (docFileInput.files && docFileInput.files[0]) {
      uploadDocumentFile(docFileInput.files[0]);
    }
  });

  appShell.addEventListener("dragover", (event) => {
    event.preventDefault();
    appShell.classList.add("is-drag-over");
  });

  appShell.addEventListener("dragleave", (event) => {
    if (!appShell.contains(event.relatedTarget)) {
      appShell.classList.remove("is-drag-over");
    }
  });

  appShell.addEventListener("drop", (event) => {
    event.preventDefault();
    appShell.classList.remove("is-drag-over");
    const file = event.dataTransfer?.files?.[0];
    if (file) {
      uploadDocumentFile(file);
    }
  });

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(promptInput.value);
  });

  promptInput.addEventListener("input", autoResizeTextarea);

  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage(promptInput.value);
    }
  });

  stopBtn.addEventListener("click", () => {
    activeAbortControllers.forEach((ctrl) => ctrl.abort());
  });

  modelSelect.addEventListener("change", () => {
    savePreferredModel(modelSelect.value);
    renderModelsModalLists();
  });

  compareToggleBtn.addEventListener("click", () => {
    compareMode = !compareMode;
    compareBar.hidden = !compareMode;
    compareToggleBtn.classList.toggle("btn-active", compareMode);
    compareToggleBtn.setAttribute("aria-pressed", String(compareMode));
  });

  streamToggleBtn.addEventListener("click", () => {
    streamEnabled = !streamEnabled;
    streamToggleBtn.textContent = streamEnabled ? "Stream: ON" : "Stream: OFF";
    streamToggleBtn.classList.toggle("btn-active", streamEnabled);
    streamToggleBtn.setAttribute("aria-pressed", String(streamEnabled));
  });

  manageModelsBtn.addEventListener("click", () => {
    modelsModal.hidden = false;
    async function loadRagStatus() {
    try {
      const res = await fetch("/api/rag/status");
      if (res.status === 401) return;
      const data = await res.json();
      if (ragStatDocs) ragStatDocs.textContent = data.document_count ?? 0;
      if (ragStatChunks) ragStatChunks.textContent = data.chunk_count ?? 0;
      if (ragStatEmbedded) ragStatEmbedded.textContent = data.embedded_chunk_count ?? 0;
      if (ragEmbedModelName) ragEmbedModelName.textContent = data.embed_model || "all-minilm";
    } catch {
      // Non-blocking
    }
  }

  async function reindexRagEmbeddings() {
    ragReindexBtn.disabled = true;
    ragActionStatus.hidden = false;
    ragActionStatus.classList.remove("is-error");
    ragActionStatus.textContent = "Generating vector embeddings with Ollama...";
    try {
      const res = await fetch("/api/rag/reindex", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        ragActionStatus.classList.add("is-error");
        ragActionStatus.textContent = data.error || "Failed to generate embeddings.";
      } else {
        ragActionStatus.textContent = `Success: Embedded ${data.embedded_chunks} of ${data.total_chunks} chunks using ${data.embed_model}.`;
        loadRagStatus();
      }
    } catch (err) {
      ragActionStatus.classList.add("is-error");
      ragActionStatus.textContent = err.message || "Failed to connect to embedding endpoint.";
    } finally {
      ragReindexBtn.disabled = false;
    }
  }

  async function searchRagKnowledge(query) {
    ragSearchResults.innerHTML = '<span class="modal-subtitle">Searching hybrid index...</span>';
    try {
      const res = await fetch(`/api/documents/search?q=${encodeURIComponent(query)}`);
      const data = await res.json();
      if (!res.ok) {
        ragSearchResults.innerHTML = `<span class="auth-alert">${data.error || "Search error"}</span>`;
        return;
      }
      if (!data.results || data.results.length === 0) {
        ragSearchResults.innerHTML = '<span class="modal-subtitle">No matching excerpts found.</span>';
        return;
      }
      ragSearchResults.innerHTML = "";
      data.results.forEach((item) => {
        const card = document.createElement("div");
        card.className = "rag-chunk-card";
        const header = document.createElement("div");
        header.className = "rag-chunk-header";
        header.innerHTML = `<span>${escapeHtml(item.filename)} · p. ${item.page_number}</span><span class="rag-chunk-mode">${escapeHtml(item.retrieval_mode || data.retrieval_mode)} · score ${item.score}</span>`;
        const body = document.createElement("div");
        body.className = "rag-chunk-body";
        body.textContent = item.content;
        card.appendChild(header);
        card.appendChild(body);
        ragSearchResults.appendChild(card);
      });
    } catch (err) {
      ragSearchResults.innerHTML = `<span class="auth-alert">${err.message || "Search failed"}</span>`;
    }
  }

  if (ragBtn) {
    ragBtn.addEventListener("click", () => {
      ragModal.hidden = false;
      loadRagStatus();
    });
  }

  if (closeRagModalBtn) {
    closeRagModalBtn.addEventListener("click", () => {
      ragModal.hidden = true;
    });
  }

  if (ragModal) {
    ragModal.addEventListener("click", (e) => {
      if (e.target === ragModal) ragModal.hidden = true;
    });
  }

  if (ragReindexBtn) {
    ragReindexBtn.addEventListener("click", reindexRagEmbeddings);
  }

  if (ragSearchForm) {
    ragSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      searchRagKnowledge(ragSearchInput.value.trim());
    });
  }

  refreshHealthAndModels();
  });

  closeModelsModalBtn.addEventListener("click", () => {
    modelsModal.hidden = true;
  });

  modelsModal.addEventListener("click", (event) => {
    if (event.target === modelsModal) {
      modelsModal.hidden = true;
    }
  });

  pullModelForm.addEventListener("submit", (event) => {
    event.preventDefault();
    pullModel(pullModelInput.value);
  });

  newChatBtn.addEventListener("click", resetChat);
  statusPill.addEventListener("click", refreshHealthAndModels);

  toggleSystemBtn.addEventListener("click", () => {
    const nextHidden = !systemPanel.hidden;
    systemPanel.hidden = nextHidden;
    toggleSystemBtn.setAttribute("aria-expanded", String(!nextHidden));
  });

  resetSystemBtn.addEventListener("click", () => {
    systemPromptInput.value = defaultSystemPrompt || "";
  });

  chatMessages.addEventListener("click", async (event) => {
    const promptChip = event.target.closest(".prompt-chip");
    if (promptChip && promptChip.dataset.prompt) {
      sendMessage(promptChip.dataset.prompt);
      return;
    }

    const copyBtn = event.target.closest(".copy-code-btn");
    if (copyBtn) {
      const codeEl = copyBtn.closest(".code-block")?.querySelector("pre code");
      if (!codeEl) {
        return;
      }
      try {
        await navigator.clipboard.writeText(codeEl.textContent || "");
        copyBtn.textContent = "Copied!";
        setTimeout(() => {
          copyBtn.textContent = "Copy";
        }, 1400);
      } catch {
        copyBtn.textContent = "Failed";
      }
    }
  });

  async function loadRagStatus() {
    try {
      const res = await fetch("/api/rag/status");
      if (res.status === 401) return;
      const data = await res.json();
      if (ragStatDocs) ragStatDocs.textContent = data.document_count ?? 0;
      if (ragStatChunks) ragStatChunks.textContent = data.chunk_count ?? 0;
      if (ragStatEmbedded) ragStatEmbedded.textContent = data.embedded_chunk_count ?? 0;
      if (ragEmbedModelName) ragEmbedModelName.textContent = data.embed_model || "all-minilm";
    } catch {
      // Non-blocking
    }
  }

  async function reindexRagEmbeddings() {
    ragReindexBtn.disabled = true;
    ragActionStatus.hidden = false;
    ragActionStatus.classList.remove("is-error");
    ragActionStatus.textContent = "Generating vector embeddings with Ollama...";
    try {
      const res = await fetch("/api/rag/reindex", { method: "POST" });
      const data = await res.json();
      if (!res.ok) {
        ragActionStatus.classList.add("is-error");
        ragActionStatus.textContent = data.error || "Failed to generate embeddings.";
      } else {
        ragActionStatus.textContent = `Success: Embedded ${data.embedded_chunks} of ${data.total_chunks} chunks using ${data.embed_model}.`;
        loadRagStatus();
      }
    } catch (err) {
      ragActionStatus.classList.add("is-error");
      ragActionStatus.textContent = err.message || "Failed to connect to embedding endpoint.";
    } finally {
      ragReindexBtn.disabled = false;
    }
  }

  async function searchRagKnowledge(query) {
    ragSearchResults.innerHTML = '<span class="modal-subtitle">Searching hybrid index...</span>';
    try {
      const res = await fetch(`/api/documents/search?q=${encodeURIComponent(query)}`);
      const data = await res.json();
      if (!res.ok) {
        ragSearchResults.innerHTML = `<span class="auth-alert">${data.error || "Search error"}</span>`;
        return;
      }
      if (!data.results || data.results.length === 0) {
        ragSearchResults.innerHTML = '<span class="modal-subtitle">No matching excerpts found.</span>';
        return;
      }
      ragSearchResults.innerHTML = "";
      data.results.forEach((item) => {
        const card = document.createElement("div");
        card.className = "rag-chunk-card";
        const header = document.createElement("div");
        header.className = "rag-chunk-header";
        header.innerHTML = `<span>${escapeHtml(item.filename)} · p. ${item.page_number}</span><span class="rag-chunk-mode">${escapeHtml(item.retrieval_mode || data.retrieval_mode)} · score ${item.score}</span>`;
        const body = document.createElement("div");
        body.className = "rag-chunk-body";
        body.textContent = item.content;
        card.appendChild(header);
        card.appendChild(body);
        ragSearchResults.appendChild(card);
      });
    } catch (err) {
      ragSearchResults.innerHTML = `<span class="auth-alert">${err.message || "Search failed"}</span>`;
    }
  }

  if (ragBtn) {
    ragBtn.addEventListener("click", () => {
      ragModal.hidden = false;
      loadRagStatus();
    });
  }

  if (closeRagModalBtn) {
    closeRagModalBtn.addEventListener("click", () => {
      ragModal.hidden = true;
    });
  }

  if (ragModal) {
    ragModal.addEventListener("click", (e) => {
      if (e.target === ragModal) ragModal.hidden = true;
    });
  }

  if (ragReindexBtn) {
    ragReindexBtn.addEventListener("click", reindexRagEmbeddings);
  }

  if (ragSearchForm) {
    ragSearchForm.addEventListener("submit", (e) => {
      e.preventDefault();
      searchRagKnowledge(ragSearchInput.value.trim());
    });
  }

  if (sidebarToggleBtn && chatSidebar) {
    sidebarToggleBtn.addEventListener("click", () => {
      chatSidebar.hidden = !chatSidebar.hidden;
    });
  }

  if (sidebarNewBtn) {
    sidebarNewBtn.addEventListener("click", startNewConversation);
  }

  refreshHealthAndModels();
  loadDocuments();
  loadConversations();
  promptInput.focus();
})();
