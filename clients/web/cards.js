(() => {
  "use strict";

  function createCardsController(state, els, hooks) {
    function setDrawerOpen(open) {
      els.drawer.dataset.open = open ? "true" : "false";
      els.drawerToggle.setAttribute("aria-expanded", open ? "true" : "false");
    }

    function appendBubble(role, text, interim = false) {
      const div = document.createElement("div");
      div.className = `bubble bubble-${role}`;
      if (interim) div.dataset.interim = "1";
      const label = document.createElement("span");
      label.className = "bubble-role";
      label.textContent = role;
      const body = document.createElement("span");
      body.className = "bubble-body";
      body.textContent = text;
      div.append(label, body);
      els.transcriptFeed.appendChild(div);
      els.transcriptFeed.scrollTop = els.transcriptFeed.scrollHeight;
      return div;
    }

    function renderCard(card) {
      state.cards.unshift(card);
      els.cardCount.textContent = String(state.cards.length);
      els.cardEmpty.classList.add("hidden");

      const el = document.createElement("article");
      el.className = "rich-card";
      el.dataset.cardId = card.id || "";

      const head = document.createElement("div");
      head.className = "rich-card-head";
      const title = document.createElement("span");
      title.className = "rich-card-title";
      title.textContent = card.title || "Card";
      const kind = document.createElement("span");
      kind.className = "rich-card-kind";
      kind.textContent = card.kind || "info";
      head.append(title, kind);
      el.appendChild(head);

      if (card.summary) {
        const summary = document.createElement("p");
        summary.className = "rich-card-summary";
        summary.textContent = card.summary;
        el.appendChild(summary);
      }

      if (card.payload && typeof card.payload === "object") {
        const entries = Object.entries(card.payload);
        if (entries.length > 0) {
          const kv = document.createElement("div");
          kv.className = "rich-card-kv";
          for (const [k, v] of entries) {
            const dk = document.createElement("span");
            dk.className = "rich-card-k";
            dk.textContent = k;
            const dv = document.createElement("span");
            dv.className = "rich-card-v";
            dv.textContent = typeof v === "object" ? JSON.stringify(v) : String(v);
            kv.append(dk, dv);
          }
          el.appendChild(kv);
        }
      }

      if (Array.isArray(card.actions) && card.actions.length > 0) {
        const actionsWrap = document.createElement("div");
        actionsWrap.className = "rich-card-actions";
        for (const act of card.actions) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "btn btn-sm";
          btn.textContent = act.label || act.id || "Run";
          btn.addEventListener("click", () => {
            hooks.sendCommandText(act.command || act.label || act.id || "");
          });
          actionsWrap.appendChild(btn);
        }
        el.appendChild(actionsWrap);
      }

      els.cardList.prepend(el);
      setDrawerOpen(true);
    }

    function markApprovalResolved(id, approved) {
      const card = els.approvalStack.querySelector(`[data-approval-id="${CSS.escape(id)}"]`);
      if (!card) return;
      card.dataset.resolved = approved ? "approved" : "denied";
      const actions = card.querySelector(".approval-actions");
      if (actions) {
        const pill = document.createElement("span");
        pill.className = "pill";
        pill.textContent = approved ? "approved" : "denied";
        actions.replaceChildren(pill);
      }
    }

    function renderApprovalRequest(req) {
      const id = req.approval_id || req.id;
      if (!id) return;
      const existing = els.approvalStack.querySelector(`[data-approval-id="${CSS.escape(id)}"]`);
      if (existing) existing.remove();

      const card = document.createElement("div");
      card.className = "approval-card";
      card.dataset.approvalId = id;

      const meta = document.createElement("div");
      meta.className = "approval-meta";
      const h4 = document.createElement("h4");
      h4.textContent = `Approval required: ${req.tool || "tool"}`;
      const p = document.createElement("p");
      p.textContent = req.summary || "Confirm action";
      meta.append(h4, p);

      if (req.sha256) {
        const dig = document.createElement("div");
        dig.className = "approval-digest";
        dig.textContent = `sha256:${String(req.sha256).slice(0, 16)}`;
        meta.appendChild(dig);
      }

      const actions = document.createElement("div");
      actions.className = "approval-actions";

      const approveBtn = document.createElement("button");
      approveBtn.type = "button";
      approveBtn.className = "btn btn-approve";
      approveBtn.dataset.action = "approve";
      approveBtn.textContent = "Approve";

      const denyBtn = document.createElement("button");
      denyBtn.type = "button";
      denyBtn.className = "btn btn-danger";
      denyBtn.dataset.action = "deny";
      denyBtn.textContent = "Deny";

      const respond = (approved) => {
        hooks.sendApprovalResponse(id, approved);
        markApprovalResolved(id, approved);
      };

      approveBtn.addEventListener("click", () => respond(true));
      denyBtn.addEventListener("click", () => respond(false));
      actions.append(approveBtn, denyBtn);
      card.append(meta, actions);
      els.approvalStack.prepend(card);
    }

    function updateMetrics(m) {
      const fmt = (v, unit = "ms") => (typeof v === "number" ? `${Math.round(v)}${unit}` : "--");
      els.mVad.textContent = fmt(m.vad_ms);
      els.mStt.textContent = fmt(m.stt_ms);
      els.mLlm.textContent = fmt(m.llm_ttft_ms);
      els.mTts.textContent = fmt(m.tts_ttfa_ms);
      els.mTotal.textContent = fmt(m.total_ms);
      els.mRss.textContent = typeof m.rss_mb === "number" ? `${m.rss_mb.toFixed(0)}MB` : "--";
    }

    return {
      setDrawerOpen,
      appendBubble,
      renderCard,
      renderApprovalRequest,
      markApprovalResolved,
      updateMetrics,
    };
  }

  window.VoxboxCards = { createCardsController };
})();
