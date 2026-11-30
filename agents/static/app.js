(() => {
  const SESSION_STORAGE_KEY = "kurumsal_asistan_session_id";
  const CHAT_TIMEOUT_MS = 180000;

  const chatMessages = document.getElementById("chat-messages");
  const welcomeCard = document.getElementById("welcome-card");
  const chatForm = document.getElementById("chat-form");
  const mesajInput = document.getElementById("mesaj-input");
  const gonderBtn = document.getElementById("gonder-btn");
  const rolSelect = document.getElementById("rol-select");
  const yeniSohbetBtn = document.getElementById("yeni-sohbet-btn");
  const sessionBadge = document.getElementById("session-badge");
  const healthDot = document.getElementById("health-dot");
  const modelInfo = document.getElementById("model-info");

  let sessionId = "";
  let isBusy = false;

  function generateSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return `web-${window.crypto.randomUUID().slice(0, 8)}`;
    }
    return `web-${Math.random().toString(36).slice(2, 10)}`;
  }

  function initSession(forceNew = false) {
    if (!forceNew) {
      const saved = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
      if (saved) {
        sessionId = saved;
      }
    }
    if (forceNew || !sessionId) {
      sessionId = generateSessionId();
      window.sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);
    }
    sessionBadge.textContent = `Oturum: ${sessionId}`;
  }

  function setBusy(busy) {
    isBusy = busy;
    gonderBtn.disabled = busy;
    mesajInput.disabled = busy;
    rolSelect.disabled = busy;
  }

  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function hideWelcome() {
    if (welcomeCard) {
      welcomeCard.style.display = "none";
    }
  }

  function appendUserBubble(text) {
    hideWelcome();
    const row = document.createElement("div");
    row.className = "message-row user";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
  }

  function appendTypingBubble() {
    const row = document.createElement("div");
    row.className = "message-row assistant";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML =
      '<span class="typing-indicator">' +
      '<span class="typing-dot"></span>' +
      '<span class="typing-dot"></span>' +
      '<span class="typing-dot"></span>' +
      "<span>Yanıt hazırlanıyor...</span>" +
      "</span>";

    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function buildMetaTags(secilenAjan, kullanilanAraclar) {
    const container = document.createElement("div");
    container.className = "meta-tags";

    const ajan = (secilenAjan || "genel").toLowerCase();
    const agentTag = document.createElement("span");
    const knownAgent = ["envanter", "ik", "genel"].includes(ajan) ? ajan : "genel";
    agentTag.className = `tag tag-agent-${knownAgent}`;
    agentTag.textContent = `Agent: ${knownAgent}`;
    container.appendChild(agentTag);

    const araclar = Array.isArray(kullanilanAraclar) ? kullanilanAraclar : [];
    if (araclar.length > 0) {
      araclar.forEach((aracAdi) => {
        const toolTag = document.createElement("span");
        toolTag.className = "tag tag-tool";
        toolTag.textContent = `Tool: ${aracAdi}`;
        container.appendChild(toolTag);
      });
    } else {
      const noTool = document.createElement("span");
      noTool.className = "tag tag-none";
      noTool.textContent = "Araç kullanılmadı";
      container.appendChild(noTool);
    }

    return container;
  }

  function buildApprovalBox(onayIstegi) {
    const box = document.createElement("div");
    box.className = "approval-box";

    const title = document.createElement("div");
    title.className = "approval-title";
    title.textContent = "İnsan Onayı Gerekli (Yazma İşlemi)";
    box.appendChild(title);

    if (onayIstegi && Array.isArray(onayIstegi.islemler) && onayIstegi.islemler.length > 0) {
      const pre = document.createElement("pre");
      pre.className = "approval-details";
      pre.textContent = onayIstegi.islemler
        .map((islem) => `${islem.arac}(${JSON.stringify(islem.argumanlar || {}, null, 2)})`)
        .join("\n");
      box.appendChild(pre);
    }

    const actions = document.createElement("div");
    actions.className = "approval-actions";

    const approveBtn = document.createElement("button");
    approveBtn.type = "button";
    approveBtn.className = "btn-approve";
    approveBtn.textContent = "Onayla";

    const rejectBtn = document.createElement("button");
    rejectBtn.type = "button";
    rejectBtn.className = "btn-reject";
    rejectBtn.textContent = "Reddet";

    const statusNote = document.createElement("span");
    statusNote.className = "approval-status-note";

    async function handleDecision(onay) {
      if (isBusy) return;
      approveBtn.disabled = true;
      rejectBtn.disabled = true;
      statusNote.textContent = onay ? "Onaylandı — yürütülüyor..." : "Reddedildi — iptal ediliyor...";
      await sendChatRequest({ onay });
      statusNote.textContent = onay ? "Onaylandı" : "Reddedildi";
    }

    approveBtn.addEventListener("click", () => handleDecision(true));
    rejectBtn.addEventListener("click", () => handleDecision(false));

    actions.appendChild(approveBtn);
    actions.appendChild(rejectBtn);
    actions.appendChild(statusNote);
    box.appendChild(actions);
    return box;
  }

  function appendAssistantBubble(data, isError = false) {
    hideWelcome();
    const row = document.createElement("div");
    row.className = "message-row assistant";

    const bubble = document.createElement("div");
    bubble.className = isError ? "bubble error-bubble" : "bubble";
    bubble.textContent = data.yanit || "(Boş yanıt)";

    if (!isError && data.durum === "onay_bekliyor") {
      bubble.appendChild(buildApprovalBox(data.onay_istegi));
    }

    row.appendChild(bubble);

    if (!isError) {
      row.appendChild(buildMetaTags(data.secilen_ajan, data.kullanilan_araclar));
    }

    chatMessages.appendChild(row);
    scrollToBottom();
  }

  async function sendChatRequest({ message = null, onay = null }) {
    setBusy(true);
    const typingRow = appendTypingBubble();

    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), CHAT_TIMEOUT_MS);

    try {
      const payload = {
        session_id: sessionId,
        rol: rolSelect.value,
        kullanici: `web.${rolSelect.value}@ornek-kurum.local`,
      };
      if (message !== null) {
        payload.message = message;
      }
      if (onay !== null) {
        payload.onay = onay;
      }

      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const body = await response.json().catch(() => ({}));
      typingRow.remove();

      if (!response.ok) {
        const detail = body.detail || `HTTP ${response.status} hatası oluştu.`;
        appendAssistantBubble({ yanit: `Hata: ${detail}` }, true);
        return;
      }

      appendAssistantBubble(body, false);
    } catch (err) {
      typingRow.remove();
      const msg =
        err && err.name === "AbortError"
          ? "İstek zaman aşımına uğradı (180 sn). Lütfen tekrar deneyin."
          : `Sunucuya bağlanılamadı: ${err.message || err}`;
      appendAssistantBubble({ yanit: msg }, true);
    } finally {
      window.clearTimeout(timer);
      setBusy(false);
      mesajInput.focus();
    }
  }

  async function loadHealth() {
    try {
      const resp = await fetch("/health");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      healthDot.className = "brand-dot online";
      healthDot.title = "Servis çevrimiçi";
      modelInfo.textContent = `LLM: ${data.llm_provider} (${data.llm_model}) · Langfuse: ${data.langfuse_mode}`;
    } catch (_err) {
      healthDot.className = "brand-dot offline";
      healthDot.title = "Servis erişilemiyor";
      modelInfo.textContent = "Sunucu sağlık kontrolü başarısız";
    }
  }

  function resetChat() {
    if (isBusy) return;
    initSession(true);
    chatMessages.querySelectorAll(".message-row").forEach((el) => el.remove());
    if (welcomeCard) {
      welcomeCard.style.display = "block";
    }
    mesajInput.value = "";
    mesajInput.style.height = "auto";
    mesajInput.focus();
  }

  chatForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (isBusy) return;
    const text = mesajInput.value.trim();
    if (!text) return;

    mesajInput.value = "";
    mesajInput.style.height = "auto";
    appendUserBubble(text);
    await sendChatRequest({ message: text });
  });

  mesajInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      chatForm.requestSubmit();
    }
  });

  mesajInput.addEventListener("input", () => {
    mesajInput.style.height = "auto";
    mesajInput.style.height = `${Math.min(mesajInput.scrollHeight, 140)}px`;
  });

  yeniSohbetBtn.addEventListener("click", resetChat);

  document.querySelectorAll(".prompt-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      if (isBusy) return;
      const prompt = chip.getAttribute("data-prompt") || "";
      if (!prompt) return;
      appendUserBubble(prompt);
      await sendChatRequest({ message: prompt });
    });
  });

  initSession(false);
  loadHealth();
})();
