(() => {
  const statConvs = document.getElementById("stat-convs");
  const statMsgs = document.getElementById("stat-msgs");
  const statTasksOpen = document.getElementById("stat-tasks-open");
  const statDocs = document.getElementById("stat-docs");
  const statEmbeddedChunks = document.getElementById("stat-embedded-chunks");

  const newTaskForm = document.getElementById("new-task-form");
  const newTaskTitle = document.getElementById("new-task-title");
  const newTaskDue = document.getElementById("new-task-due");
  const newTaskPriority = document.getElementById("new-task-priority");
  const tasksList = document.getElementById("tasks-list");

  const newNoteForm = document.getElementById("new-note-form");
  const newNoteTitle = document.getElementById("new-note-title");
  const newNoteContent = document.getElementById("new-note-content");
  const newNotePinned = document.getElementById("new-note-pinned");
  const notesList = document.getElementById("notes-list");

  const dashConvsList = document.getElementById("dash-convs-list");
  const dashDocsList = document.getElementById("dash-docs-list");

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  async function loadDashboard() {
    try {
      const res = await fetch("/api/dashboard");
      if (res.status === 401) {
        window.location.href = "/login";
        return;
      }
      const data = await res.json();
      renderStats(data.stats);
      renderTasks(data.tasks);
      renderNotes(data.notes);
      renderRecentConversations(data.recent_conversations);
      renderDocuments(data.documents);
    } catch {
      // Non-blocking
    }
  }

  function renderStats(stats) {
    if (!stats) return;
    statConvs.textContent = stats.total_conversations ?? 0;
    statMsgs.textContent = stats.total_messages ?? 0;
    statTasksOpen.textContent = stats.open_tasks ?? 0;
    statDocs.textContent = stats.total_documents ?? 0;
    statEmbeddedChunks.textContent = stats.embedded_chunks ?? 0;
  }

  function renderTasks(tasks) {
    if (!Array.isArray(tasks) || tasks.length === 0) {
      tasksList.innerHTML = '<p class="modal-subtitle">No tasks yet. Create one above to stay organized!</p>';
      return;
    }
    tasksList.innerHTML = "";
    tasks.forEach((t) => {
      const item = document.createElement("div");
      item.className = `dash-task-item ${t.status === "done" ? "is-done" : ""}`;

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = t.status === "done";
      checkbox.addEventListener("change", async () => {
        const newStatus = checkbox.checked ? "done" : "todo";
        await fetch(`/api/tasks/${t.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: newStatus }),
        });
        loadDashboard();
      });

      const textCol = document.createElement("div");
      textCol.className = "dash-task-col";

      const titleSpan = document.createElement("span");
      titleSpan.className = "dash-task-title";
      titleSpan.textContent = t.title;

      const metaRow = document.createElement("div");
      metaRow.className = "dash-task-meta";

      const badge = document.createElement("span");
      badge.className = `priority-badge priority-${t.priority}`;
      badge.textContent = t.priority;
      metaRow.appendChild(badge);

      if (t.due_date) {
        const dueSpan = document.createElement("span");
        dueSpan.className = "dash-task-due";
        dueSpan.textContent = `Due ${t.due_date}`;
        metaRow.appendChild(dueSpan);
      }

      textCol.appendChild(titleSpan);
      textCol.appendChild(metaRow);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-chip-delete";
      delBtn.title = "Delete task";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/tasks/${t.id}`, { method: "DELETE" });
        loadDashboard();
      });

      item.appendChild(checkbox);
      item.appendChild(textCol);
      item.appendChild(delBtn);
      tasksList.appendChild(item);
    });
  }

  function renderNotes(notes) {
    if (!Array.isArray(notes) || notes.length === 0) {
      notesList.innerHTML = '<p class="modal-subtitle">No notes added. Pinned notes serve as personal memory for Nexa.</p>';
      return;
    }
    notesList.innerHTML = "";
    notes.forEach((n) => {
      const card = document.createElement("div");
      card.className = `dash-note-card ${n.pinned ? "is-pinned" : ""}`;

      const header = document.createElement("div");
      header.className = "dash-note-header";

      const title = document.createElement("span");
      title.className = "dash-note-title";
      title.textContent = n.title;

      const actions = document.createElement("div");
      actions.className = "dash-note-actions";

      const pinBtn = document.createElement("button");
      pinBtn.type = "button";
      pinBtn.className = "btn-link";
      pinBtn.textContent = n.pinned ? "Unpin" : "Pin";
      pinBtn.addEventListener("click", async () => {
        await fetch(`/api/notes/${n.id}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pinned: !n.pinned }),
        });
        loadDashboard();
      });

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-chip-delete";
      delBtn.textContent = "×";
      delBtn.title = "Delete note";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/notes/${n.id}`, { method: "DELETE" });
        loadDashboard();
      });

      actions.appendChild(pinBtn);
      actions.appendChild(delBtn);
      header.appendChild(title);
      header.appendChild(actions);

      const content = document.createElement("div");
      content.className = "dash-note-body";
      content.textContent = n.content;

      card.appendChild(header);
      card.appendChild(content);
      notesList.appendChild(card);
    });
  }

  function renderRecentConversations(convs) {
    if (!Array.isArray(convs) || convs.length === 0) {
      dashConvsList.innerHTML = '<p class="modal-subtitle">No conversations yet.</p>';
      return;
    }
    dashConvsList.innerHTML = "";
    convs.forEach((c) => {
      const row = document.createElement("div");
      row.className = "dash-conv-row";

      const left = document.createElement("div");
      left.className = "dash-conv-left";

      const link = document.createElement("a");
      link.href = `/?conv=${c.id}`;
      link.className = "dash-conv-title";
      link.textContent = c.title;

      const meta = document.createElement("span");
      meta.className = "dash-conv-meta";
      meta.textContent = `${c.message_count} messages · ${c.model || "default"} · ${new Date(c.updated_at).toLocaleDateString()}`;

      left.appendChild(link);
      left.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-chip-delete";
      delBtn.title = "Delete conversation";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/conversations/${c.id}`, { method: "DELETE" });
        loadDashboard();
      });

      row.appendChild(left);
      row.appendChild(delBtn);
      dashConvsList.appendChild(row);
    });
  }

  function renderDocuments(docs) {
    if (!Array.isArray(docs) || docs.length === 0) {
      dashDocsList.innerHTML = '<p class="modal-subtitle">No indexed documents found. Upload PDFs from the chat screen.</p>';
      return;
    }
    dashDocsList.innerHTML = "";
    docs.forEach((d) => {
      const row = document.createElement("div");
      row.className = "dash-conv-row";

      const left = document.createElement("div");
      left.className = "dash-conv-left";

      const name = document.createElement("span");
      name.className = "dash-conv-title";
      name.textContent = d.filename;

      const meta = document.createElement("span");
      meta.className = "dash-conv-meta";
      meta.textContent = `${d.chunk_count} chunks (${d.embedded_count} embedded) · ${d.file_type.toUpperCase()} · ${(d.file_size / 1024).toFixed(1)} KB`;

      left.appendChild(name);
      left.appendChild(meta);

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "doc-chip-delete";
      delBtn.title = "Delete document";
      delBtn.textContent = "×";
      delBtn.addEventListener("click", async () => {
        await fetch(`/api/documents/${d.id}`, { method: "DELETE" });
        loadDashboard();
      });

      row.appendChild(left);
      row.appendChild(delBtn);
      dashDocsList.appendChild(row);
    });
  }

  newTaskForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = newTaskTitle.value.trim();
    if (!title) return;
    const due = newTaskDue.value || null;
    const pri = newTaskPriority.value;

    await fetch("/api/tasks", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, due_date: due, priority: pri }),
    });

    newTaskTitle.value = "";
    newTaskDue.value = "";
    loadDashboard();
  });

  newNoteForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const title = newNoteTitle.value.trim();
    const content = newNoteContent.value.trim();
    if (!content) return;
    const pinned = newNotePinned.checked;

    await fetch("/api/notes", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, content, pinned }),
    });

    newNoteTitle.value = "";
    newNoteContent.value = "";
    newNotePinned.checked = false;
    loadDashboard();
  });

  loadDashboard();
})();
