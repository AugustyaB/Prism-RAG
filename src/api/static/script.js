/**
 * Project-RAG_LLM Enterprise Studio — Stateful Frontend Controller
 * Layer: L5A (Stateful API-Connected Views)
 * Contract: ZERO emojis, 100% inline SVG icons, strict JWT RBAC & multi-tenant state isolation.
 */

// ---------------------------------------------------------------------------
// 1. STATE STORE & PRE-SEEDED DEMO PERSONAS
// ---------------------------------------------------------------------------
function safeStorageGet(key, fallback = null) {
  try {
    const val = localStorage.getItem(key);
    return val !== null ? val : fallback;
  } catch (_err) {
    return fallback;
  }
}

function safeStorageSet(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch (_err) {
    // Ignore storage quota or private browsing errors
  }
}

function safeStorageRemove(key) {
  try {
    localStorage.removeItem(key);
  } catch (_err) {
    // Ignore storage quota or private browsing errors
  }
}

const state = {
  currentUser: null,
  token: null,
  mode: 'hybrid_rerank',
  provider: 'lmstudio',
  geminiApiKey: safeStorageGet('rag_gemini_api_key', ''),
  activeSessionId: safeStorageGet('rag_active_session_id', null),
  sessionTurnCount: 0,
  pollingIntervals: {},
  pollingTimeouts: {},
  pollingAbortControllers: {},
  uploadQueue: {},
  cooldownCountdownTimer: null,
  capabilities: {
    mode: 'full_stack',
    auth_enabled: false,
    upload_enabled: true,
    stream_enabled: true,
    sessions_enabled: true,
    metrics_enabled: true,
    team_enabled: true,
    storage_config_enabled: true,
  },
  capabilitiesLoaded: false,
  demoIndex: null,
  demoIndexPromise: null,
  showcaseUploads: {
    documents: [],
    chunks: [],
  },
  selectedFileHashes: new Set(),
  loadedDocs: [],
  docFilterQuery: '',
  serverGeminiConfigured: false,
  activeQueryAbortController: null,
  isSubmittingQuery: false,
};

// Optional Motion.dev v12 spring runtime (progressive enhancement; graceful offline fallback)
let motionAnimateFn = null;
(function loadMotionEngine() {
  try {
    import('https://cdn.jsdelivr.net/npm/motion@12.43.0/+esm')
      .then((mod) => {
        if (mod && typeof mod.animate === 'function') {
          motionAnimateFn = mod.animate;
        }
      })
      .catch(() => {});
  } catch (_err) {}
})();

function animateMotion(target, keyframes, options = {}) {
  if (!target) return null;
  if (motionAnimateFn) {
    try {
      return motionAnimateFn(target, keyframes, options);
    } catch (_err) {}
  }
  if (typeof target.animate === 'function' && keyframes && !options.type) {
    try {
      const durationMs = Math.round((options.duration || 0.2) * 1000);
      const easing = Array.isArray(options.ease)
        ? `cubic-bezier(${options.ease.join(',')})`
        : typeof options.ease === 'string'
          ? options.ease
          : 'ease-out';
      const propKeys = Object.keys(keyframes);
      const firstVal = keyframes[propKeys[0]];
      const frameCount = Array.isArray(firstVal) ? firstVal.length : 1;
      const frames = [];
      for (let i = 0; i < frameCount; i += 1) {
        const frame = {};
        propKeys.forEach((k) => {
          const v = keyframes[k];
          frame[k] = Array.isArray(v) ? v[i] : v;
        });
        frames.push(frame);
      }
      return target.animate(frames, { duration: durationMs, easing, fill: 'forwards' });
    } catch (_err) {}
  }
  return null;
}

function animateCheckboxElement(inputEl) {
  if (!inputEl) return;
  const wrap = inputEl.closest('.motion-checkbox');
  if (!wrap) return;
  const box = wrap.querySelector('.motion-checkbox-box');
  const path = wrap.querySelector('.motion-check-path');
  const isChecked = Boolean(inputEl.checked);

  if (box) {
    animateMotion(
      box,
      { scale: isChecked ? [0.86, 1.12, 1] : [0.94, 1] },
      { type: 'spring', stiffness: 520, damping: 24, duration: 0.24 }
    );
  }
  if (path) {
    const anim = animateMotion(
      path,
      {
        strokeDashoffset: isChecked ? [1, 0] : [0, 1],
        opacity: isChecked ? [0, 1] : [1, 0],
      },
      { duration: 0.18, ease: [0.22, 1, 0.36, 1] }
    );
    const cleanupPath = () => {
      path.style.strokeDashoffset = '';
      path.style.opacity = '';
    };
    if (anim && anim.finished && typeof anim.finished.then === 'function') {
      anim.finished.then(cleanupPath).catch(cleanupPath);
    } else {
      cleanupPath();
    }
  }
}

function toggleAccordionSection(sectionEl, forceExpand = null) {
  if (!sectionEl) return;
  const trigger = sectionEl.querySelector('.accordion-trigger');
  const body = sectionEl.querySelector('.accordion-body');
  const inner = body ? body.querySelector('.accordion-inner') : null;
  const chevron = sectionEl.querySelector('.accordion-chevron');
  if (!trigger || !body) return;

  const isExpanded = trigger.getAttribute('aria-expanded') === 'true';
  const shouldOpen = forceExpand !== null ? Boolean(forceExpand) : !isExpanded;
  if (isExpanded === shouldOpen) return;

  const seq = (sectionEl._accordionSeq = (sectionEl._accordionSeq || 0) + 1);
  trigger.setAttribute('aria-expanded', shouldOpen ? 'true' : 'false');

  if (chevron) {
    animateMotion(
      chevron,
      { rotate: shouldOpen ? [-90, 0] : [0, -90] },
      { duration: 0.18, ease: [0.22, 1, 0.36, 1] }
    );
  }

  if (shouldOpen) {
    body.classList.remove('is-collapsed');
    const targetH = Math.ceil(
      inner ? inner.getBoundingClientRect().height : body.scrollHeight || 0
    );
    body.style.height = '0px';
    body.style.opacity = '0';
    void body.offsetHeight;
    const anim = animateMotion(
      body,
      { height: ['0px', `${targetH}px`], opacity: [0, 1] },
      { duration: 0.22, ease: [0.22, 1, 0.36, 1] }
    );
    const finishOpen = () => {
      if (sectionEl._accordionSeq !== seq) return;
      body.style.height = 'auto';
      body.style.opacity = '';
    };
    if (anim && anim.finished && typeof anim.finished.then === 'function') {
      anim.finished.then(finishOpen).catch(finishOpen);
    } else {
      finishOpen();
    }
  } else {
    const startH = Math.ceil(
      inner ? inner.getBoundingClientRect().height : body.scrollHeight || body.offsetHeight || 0
    );
    body.style.height = `${startH}px`;
    body.style.opacity = '1';
    void body.offsetHeight;
    const anim = animateMotion(
      body,
      { height: [`${startH}px`, '0px'], opacity: [1, 0] },
      { duration: 0.16, ease: [0.22, 1, 0.36, 1] }
    );
    const finishClose = () => {
      if (sectionEl._accordionSeq !== seq) return;
      body.classList.add('is-collapsed');
      body.style.height = '';
      body.style.opacity = '';
    };
    if (anim && anim.finished && typeof anim.finished.then === 'function') {
      anim.finished.then(finishClose).catch(finishClose);
    } else {
      finishClose();
    }
  }
}

const MODE_LABELS = {
  hybrid_rerank: 'Hybrid Rerank',
  hybrid_rrf: 'Hybrid RRF',
  vector_only: 'Dense Vector',
  bm25_only: 'BM25 Lexical',
};

const MODEL_ICONS = {
  gemini:
    '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">' +
    '<path d="M12 2.2c.6 5.1 4.7 9.2 9.8 9.8-5.1.6-9.2 4.7-9.8 9.8-.6-5.1-4.7-9.2-9.8-9.8 5.1-.6 9.2-4.7 9.8-9.8Z"/>' +
    '</svg>',
  lmstudio:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M12 3a4.2 4.2 0 0 1 3.6 2.1l3.1 5.4a4.2 4.2 0 0 1 0 4.2l-3.1 5.4A4.2 4.2 0 0 1 12 21a4.2 4.2 0 0 1-3.6-2.1L5.3 13.5a4.2 4.2 0 0 1 0-4.2l3.1-5.4A4.2 4.2 0 0 1 12 3Z"/>' +
    '<circle cx="12" cy="12" r="2.7"/>' +
    '<path d="M12 6.5v2.8M16.8 9.3l-2.4 1.4M16.8 14.7l-2.4-1.4M12 17.5v-2.8M7.2 14.7l2.4-1.4M7.2 9.3l2.4 1.4"/>' +
    '</svg>',
};

function renderComposerModelBar() {
  const triggerBtn = document.getElementById('composer-model-trigger');
  const iconSlot = document.getElementById('composer-model-icon-slot');
  if (!triggerBtn) return;

  const isGemini = state.provider === 'gemini';
  const hasClientKey = Boolean(state.geminiApiKey && state.geminiApiKey.trim());
  const hasServerKey = Boolean(state.serverGeminiConfigured);
  const geminiReady = hasClientKey || hasServerKey;

  triggerBtn.setAttribute('data-provider-active', isGemini ? 'gemini' : 'lmstudio');
  if (iconSlot) {
    iconSlot.innerHTML = isGemini ? MODEL_ICONS.gemini : MODEL_ICONS.lmstudio;
  }

  let statusLabel = 'Local';
  let keyState = 'local';
  if (isGemini) {
    if (hasClientKey) {
      statusLabel = 'Ready';
      keyState = 'ready';
    } else if (hasServerKey) {
      statusLabel = 'Server Key';
      keyState = 'ready';
    } else {
      statusLabel = 'No Key Set';
      keyState = 'missing';
    }
  }

  triggerBtn.setAttribute('data-key-state', keyState);
  triggerBtn.classList.remove('is-warn');

  const modelTitle = isGemini
    ? `Gemini 3.5 Flash (${statusLabel}) — Click to configure Model Engine`
    : 'GPT-OSS 20B (Local) — Click to configure Model Engine';
  triggerBtn.title = modelTitle;
  triggerBtn.setAttribute('aria-label', modelTitle);
}

function updateSidebarSummaries() {
  const retrievalPill = document.getElementById('retrieval-summary-pill');
  if (retrievalPill) {
    retrievalPill.textContent = MODE_LABELS[state.mode] || 'Hybrid Rerank';
  }
  renderComposerModelBar();
}

const DEMO_PERSONAS = {
  admin_default: {
    email: 'admin@default.org',
    password: 'adminpassword123',
    label: 'Admin (Default)',
  },
  manager_default: {
    email: 'manager@default.org',
    password: 'managerpassword123',
    label: 'Manager (Default)',
  },
  analyst_default: {
    email: 'analyst@default.org',
    password: 'analystpassword123',
    label: 'Analyst (Default)',
  },
  viewer_default: {
    email: 'viewer@default.org',
    password: 'viewerpassword123',
    label: 'Viewer (Default)',
  },
  admin_tenant_b: {
    email: 'admin@tenant_b.org',
    password: 'tenantbadmin123',
    label: 'Admin (Tenant B)',
  },
  viewer_tenant_b: {
    email: 'viewer@tenant_b.org',
    password: 'tenantbviewer123',
    label: 'Viewer (Tenant B)',
  },
};

// ---------------------------------------------------------------------------
// 2. INLINE SVG ICON FACTORIES (ZERO EMOJIS)
// ---------------------------------------------------------------------------
const SVG_ICONS = {
  user: '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path><circle cx="12" cy="7" r="4"></circle></svg>',
  trash: '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>',
  alert: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>',
  shield: '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>',
  clock: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><polyline points="12 6 12 12 16 14"></polyline></svg>',
  cpu: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect></svg>',
  dollar: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"></line><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"></path></svg>',
  layers: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>',
  file: '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>',
  lightning: '<svg width="10" height="10" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon></svg>',
};

// ---------------------------------------------------------------------------
// 3. UTILITY HELPERS
// ---------------------------------------------------------------------------
function escapeHtml(raw) {
  if (raw === null || raw === undefined) return '';
  return String(raw)
    .replace(/\uFFFD/g, ' ')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function getAuthHeaders(extraHeaders = {}) {
  const headers = { ...extraHeaders };
  if (state.token) {
    headers['Authorization'] = `Bearer ${state.token}`;
  }
  if (state.geminiApiKey) {
    headers['X-Gemini-API-Key'] = state.geminiApiKey;
  }
  return headers;
}

async function safeParseJson(res) {
  try {
    return await res.json();
  } catch (_err) {
    return {};
  }
}

function formatHttpError(res, data, fallbackMsg) {
  if (res.status === 429) {
    const retryAfter = res.headers.get('Retry-After') || '60';
    return `Rate limit exceeded (HTTP 429). Retry after ${retryAfter}s.`;
  }
  if (isStrictAuthFailure(res)) {
    return (data && data.detail) || 'Authentication session expired (HTTP 401). Please switch or sign in.';
  }
  if (res.status === 404) {
    return (data && data.detail) || `${fallbackMsg} (Endpoint unavailable · HTTP 404)`;
  }
  return (data && data.detail) || `${fallbackMsg} (HTTP ${res.status})`;
}

function isStrictAuthFailure(res) {
  return Boolean(
    res && res.status === 401 && state.capabilities && state.capabilities.auth_enabled === true
  );
}

function abortActiveQuery() {
  if (state.activeQueryAbortController) {
    try {
      state.activeQueryAbortController.abort();
    } catch (_err) {}
    state.activeQueryAbortController = null;
  }
  state.isSubmittingQuery = false;
  const sendBtn = document.getElementById('send-btn');
  if (sendBtn) sendBtn.disabled = false;
}

function roleClassFor(role) {
  const normalized = (role || 'VIEWER').toUpperCase();
  if (normalized === 'ADMIN') return 'role-admin';
  if (normalized === 'MANAGER') return 'role-manager';
  if (normalized === 'ANALYST') return 'role-analyst';
  return 'role-viewer';
}

function clearAllPollingIntervals() {
  Object.keys(state.pollingIntervals).forEach((jobId) => {
    clearInterval(state.pollingIntervals[jobId]);
    clearTimeout(state.pollingIntervals[jobId]);
    delete state.pollingIntervals[jobId];
  });
  if (state.pollingTimeouts) {
    Object.keys(state.pollingTimeouts).forEach((jobId) => {
      clearTimeout(state.pollingTimeouts[jobId]);
      delete state.pollingTimeouts[jobId];
    });
  }
  if (state.pollingAbortControllers) {
    Object.keys(state.pollingAbortControllers).forEach((jobId) => {
      try {
        state.pollingAbortControllers[jobId].abort();
      } catch (_err) {}
      delete state.pollingAbortControllers[jobId];
    });
  }
  state.uploadQueue = {};
  hide429CooldownBanner();
}

function setConnectionStatus(online, labelText = null) {
  const statusDot = document.getElementById('connection-status');
  const statusLabel = document.querySelector('.status-label');
  if (statusDot) {
    statusDot.classList.toggle('status-online', online);
    statusDot.classList.toggle('status-offline', !online);
  }
  if (statusLabel) {
    statusLabel.textContent = labelText || (online ? 'Connected' : 'Offline');
  }
}

// ---------------------------------------------------------------------------
// 4. MULTI-TENANT JWT STATE MACHINE & PERSONA SWITCHER
// ---------------------------------------------------------------------------
function getInitials(nameOrEmail) {
  if (!nameOrEmail) return 'AD';
  const clean = nameOrEmail.split('@')[0].replace(/[^a-zA-Z0-9]/g, ' ').trim();
  const parts = clean.split(/\s+/).filter(Boolean);
  if (parts.length >= 2) {
    return (parts[0][0] + parts[1][0]).toUpperCase();
  }
  return (clean.slice(0, 2) || 'AD').toUpperCase();
}

function updateActiveUserBadge(user) {
  const badge = document.getElementById('active-user-badge');
  const avatarInitials = document.getElementById('avatar-initials');
  if (!user) return;
  const roleUpper = (user.role || 'VIEWER').toUpperCase();
  const roleClass = roleClassFor(roleUpper);
  const initials = getInitials(user.email || user.role);

  if (avatarInitials) {
    avatarInitials.textContent = initials;
  }
  if (badge) {
    badge.innerHTML = `
      <span class="badge-email" id="current-user-email">${escapeHtml(user.email)}</span>
      <span class="badge-org" id="current-user-org">${escapeHtml(user.org_id)}</span>
      <span class="badge-role ${roleClass}" id="current-user-role">${escapeHtml(roleUpper)}</span>
    `;
  }
  updateProfileDrawer(user);
}

function renderChatEmptyState(subtitleHtml) {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return;
  const sub =
    subtitleHtml ||
    'Select specific files on the left to narrow retrieval scope, or ask across all accessible documents.';
  chatHistory.innerHTML = `
    <div class="empty-state">
      <div class="empty-emblem">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="12 2 2 7 12 12 22 7 12 2"></polygon>
          <polyline points="2 17 12 22 22 17"></polyline>
          <polyline points="2 12 12 17 22 12"></polyline>
        </svg>
      </div>
      <h2>Ask your indexed knowledge</h2>
      <p>${sub}</p>
      <div class="starter-prompts" role="group" aria-label="Suggested starter queries">
        <button type="button" class="starter-prompt-btn" data-prompt="Why does strict majority quorum help prevent split-brain?">Compare quorum &amp; split-brain protection</button>
        <button type="button" class="starter-prompt-btn" data-prompt="Summarize encryption standards and 90-day key rotation requirements.">Summarize encryption &amp; rotation rules</button>
        <button type="button" class="starter-prompt-btn" data-prompt="What are the audit retention timelines across policies and logs?">Audit retention policy timelines</button>
      </div>
    </div>
  `;
}

function syncVisibilityRolesFieldset() {
  const docVisibility = document.getElementById('doc-visibility');
  const docRolesFieldset = document.getElementById('doc-roles');
  const visBtns = document.querySelectorAll('#doc-visibility-selector .vis-seg-btn[data-visibility]');
  if (!docVisibility) return;
  const currentVal = (docVisibility.value || 'ORG').toUpperCase();
  visBtns.forEach((btn) => {
    const isMatch = (btn.dataset.visibility || '').toUpperCase() === currentVal;
    btn.classList.toggle('active', isMatch);
    btn.setAttribute('aria-checked', isMatch ? 'true' : 'false');
  });
  if (docRolesFieldset) {
    docRolesFieldset.classList.toggle('hidden', currentVal !== 'RESTRICTED');
  }
}

function updateProfileDrawer(user) {
  if (!user) return;
  const drawerAvatarInitials = document.getElementById('drawer-avatar-initials');
  const drawerEmail = document.getElementById('drawer-user-email');
  const drawerOrg = document.getElementById('drawer-user-org');
  const drawerRole = document.getElementById('drawer-user-role');

  const roleUpper = (user.role || 'VIEWER').toUpperCase();
  const roleClass = roleClassFor(roleUpper);
  const initials = getInitials(user.email || user.role);

  if (drawerAvatarInitials) drawerAvatarInitials.textContent = initials;
  if (drawerEmail) drawerEmail.textContent = user.email;
  if (drawerOrg) drawerOrg.textContent = `[${user.org_id || 'default_org'}]`;
  if (drawerRole) {
    drawerRole.textContent = roleUpper;
    drawerRole.className = `badge-role ${roleClass}`;
  }

  // Clearances Matrix
  const publicStatus = document.getElementById('clearance-public-status');
  const orgStatus = document.getElementById('clearance-org-status');
  const restrictedStatus = document.getElementById('clearance-restricted-status');

  if (publicStatus) {
    publicStatus.textContent = 'Granted';
    publicStatus.className = 'clearance-status granted';
  }
  if (orgStatus) {
    orgStatus.textContent = 'Granted';
    orgStatus.className = 'clearance-status granted';
  }
  if (restrictedStatus) {
    const hasRestricted = ['ADMIN', 'MANAGER'].includes(roleUpper);
    restrictedStatus.textContent = hasRestricted ? 'Granted' : 'Denied';
    restrictedStatus.className = `clearance-status ${hasRestricted ? 'granted' : 'denied'}`;
  }

  // Capabilities chips
  const chipsContainer = document.getElementById('role-capabilities-chips');
  if (chipsContainer) {
    let chips = [];
    if (roleUpper === 'ADMIN') {
      chips = ['Full RBAC', 'Document Ingestion', 'Metric Reset', 'Cross-Tenant Switch', 'Grounded Retrieval'];
    } else if (roleUpper === 'MANAGER') {
      chips = ['Document Ingestion', 'Restricted Docs', 'Team View', 'Grounded Retrieval'];
    } else if (roleUpper === 'ANALYST') {
      chips = ['Org Scope Docs', 'Public Docs', 'Telemetry Telemetry', 'Grounded Retrieval'];
    } else {
      chips = ['Public Scope Docs', 'Grounded Retrieval'];
    }
    chipsContainer.innerHTML = chips
      .map((chip) => `<span class="capability-chip active">${escapeHtml(chip)}</span>`)
      .join('');
  }

  // Team management section visibility
  const teamSection = document.getElementById('team-management-section');
  const teamList = document.getElementById('team-users-list');
  if (teamSection) {
    const canManageTeam = ['ADMIN', 'MANAGER'].includes(roleUpper);
    teamSection.classList.toggle('hidden', !canManageTeam);
    if (canManageTeam) {
      if (state.capabilities && !state.capabilities.team_enabled) {
        if (teamList) {
          teamList.innerHTML = '<div class="showcase-note-box">Team & RBAC directory management requires a full-stack backend deployment.</div>';
        }
      } else {
        loadTeamMembers(roleUpper === 'ADMIN');
      }
    }
  }
}

async function loadTeamMembers(isAdmin) {
  const teamList = document.getElementById('team-users-list');
  if (!teamList) return;

  try {
    const res = await fetch('/api/auth/users', {
      headers: getAuthHeaders(),
    });
    if (!res.ok) {
      teamList.innerHTML = `<p class="text-dim text-sm">Unable to load team members (${res.status}).</p>`;
      return;
    }
    const users = await safeParseJson(res);
    if (!Array.isArray(users) || users.length === 0) {
      teamList.innerHTML = `<p class="text-dim text-sm">No organization users found.</p>`;
      return;
    }

    teamList.innerHTML = users
      .map((u) => {
        const uRole = (u.role || 'VIEWER').toUpperCase();
        const uRoleClass = roleClassFor(uRole);
        const isSelf = state.currentUser && state.currentUser.id === u.id;
        const controls = isAdmin
          ? `<select class="team-role-select" data-user-id="${escapeHtml(u.id)}" ${isSelf ? 'disabled' : ''}>
              <option value="ADMIN" ${uRole === 'ADMIN' ? 'selected' : ''}>ADMIN</option>
              <option value="MANAGER" ${uRole === 'MANAGER' ? 'selected' : ''}>MANAGER</option>
              <option value="ANALYST" ${uRole === 'ANALYST' ? 'selected' : ''}>ANALYST</option>
              <option value="VIEWER" ${uRole === 'VIEWER' ? 'selected' : ''}>VIEWER</option>
            </select>`
          : `<span class="badge-role ${uRoleClass}">${escapeHtml(uRole)}</span>`;

        return `
          <div class="team-user-row" data-user-row="${escapeHtml(u.id)}">
            <div class="team-user-info">
              <span class="team-user-email" title="${escapeHtml(u.email)}">${escapeHtml(u.email)} ${isSelf ? '(you)' : ''}</span>
              <span class="team-user-meta">${escapeHtml(u.org_id || 'default_org')}</span>
            </div>
            <div class="team-user-controls">
              ${controls}
            </div>
          </div>
        `;
      })
      .join('');

    // Attach change handlers if Admin
    if (isAdmin) {
      teamList.querySelectorAll('.team-role-select').forEach((sel) => {
        sel.addEventListener('change', async (e) => {
          const userId = e.target.dataset.userId;
          const newRole = e.target.value;
          try {
            e.target.disabled = true;
            const patchRes = await fetch(`/api/auth/users/${encodeURIComponent(userId)}`, {
              method: 'PATCH',
              headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
              body: JSON.stringify({ role: newRole }),
            });
            if (patchRes.ok) {
              await loadTeamMembers(true);
            } else {
              const errData = await safeParseJson(patchRes);
              alert(formatHttpError(patchRes, errData, 'Failed to update user role'));
              await loadTeamMembers(true);
            }
          } catch (err) {
            console.error('Role update error:', err);
            await loadTeamMembers(true);
          } finally {
            e.target.disabled = false;
          }
        });
      });
    }
  } catch (err) {
    console.error('Failed to load team members:', err);
    teamList.innerHTML = `<p class="text-dim text-sm">Failed to load team members.</p>`;
  }
}

async function loadStorageStatus() {
  const localBtn = document.getElementById('storage-mode-local-btn');
  const cloudBtn = document.getElementById('storage-mode-cloud-btn');
  const cloudFields = document.getElementById('cloud-storage-fields');
  const cloudQdrantUrl = document.getElementById('cloud-qdrant-url');
  const cloudDbUrl = document.getElementById('cloud-database-url');
  const storageTestStatus = document.getElementById('storage-test-status');

  if (state.capabilities && !state.capabilities.storage_config_enabled) {
    if (storageTestStatus) {
      storageTestStatus.textContent = 'Cloud Showcase uses a static pre-indexed bundle (no server storage backend).';
      storageTestStatus.className = 'storage-test-status';
      storageTestStatus.classList.remove('hidden');
    }
    return;
  }

  try {
    const res = await fetch('/api/config/storage-status', {
      headers: getAuthHeaders(),
    });
    if (res.ok) {
      const data = await safeParseJson(res);
      const isCloud = data.storage_mode === 'cloud' || Boolean(data.is_cloud);
      state.storageMode = isCloud ? 'cloud' : 'local';

      if (localBtn && cloudBtn) {
        localBtn.classList.toggle('active', !isCloud);
        cloudBtn.classList.toggle('active', isCloud);
      }
      if (cloudFields) {
        cloudFields.classList.toggle('hidden', !isCloud);
      }
      if (cloudQdrantUrl && data.cloud_qdrant_url) {
        cloudQdrantUrl.value = data.cloud_qdrant_url;
      }
      if (cloudDbUrl && data.cloud_database_url) {
        cloudDbUrl.value = data.cloud_database_url;
      }
    }
  } catch (err) {
    console.error('Failed to load storage status:', err);
  }
}

function applyRolePermissions(user) {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const docVisibility = document.getElementById('doc-visibility');
  const docRolesFieldset = document.getElementById('doc-roles');
  const resetMetricsBtn = document.getElementById('reset-metrics-btn');
  const dropzoneText = dropZone ? dropZone.querySelector('.dropzone-text') : null;

  const roleUpper = user && user.role ? user.role.toUpperCase() : '';
  const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
  const staticMode = isCloudShowcase();
  const serverUploadAllowed = !state.capabilities || state.capabilities.upload_enabled !== false;
  const canUpload = Boolean(
    serverUploadAllowed && (!authEnforced || ['ADMIN', 'MANAGER'].includes(roleUpper))
  );
  const isAdmin = (!authEnforced || roleUpper === 'ADMIN') && serverUploadAllowed;

  if (dropZone) {
    dropZone.classList.toggle('disabled', !canUpload);
    dropZone.style.opacity = canUpload ? '1' : '0.45';
    dropZone.style.pointerEvents = canUpload ? 'auto' : 'none';
    dropZone.setAttribute('aria-disabled', canUpload ? 'false' : 'true');
  }
  if (dropzoneText) {
    if (!serverUploadAllowed) {
      dropzoneText.textContent = 'Static Showcase: Upload disabled';
    } else if (canUpload) {
      dropzoneText.textContent = staticMode
        ? 'Drag and drop PDF, TXT, or MD files here'
        : 'Drag and drop PDF here';
    } else {
      dropzoneText.textContent = 'Upload restricted (ADMIN / MANAGER only)';
    }
  }
  if (fileInput) {
    fileInput.disabled = !canUpload;
    fileInput.accept = staticMode ? '.pdf,.txt,.md' : '.pdf';
  }
  if (docVisibility) {
    docVisibility.disabled = !canUpload;
  }
  document.querySelectorAll('#doc-visibility-selector .vis-seg-btn').forEach((btn) => {
    btn.disabled = !canUpload;
  });
  if (docRolesFieldset) {
    syncVisibilityRolesFieldset();
    const checkboxes = docRolesFieldset.querySelectorAll('input[type="checkbox"]');
    checkboxes.forEach((cb) => {
      if (cb.value === 'ADMIN') {
        cb.disabled = true;
      } else {
        cb.disabled = !canUpload;
      }
    });
  }
  if (resetMetricsBtn) {
    resetMetricsBtn.classList.toggle('hidden', !isAdmin);
  }
}

function updateGeminiKeyStatusUI() {
  const statusEl = document.getElementById('gemini-key-status');
  const inputEl = document.getElementById('gemini-api-key');
  if (!statusEl) return;
  const hasKey = Boolean(state.geminiApiKey && state.geminiApiKey.trim());
  statusEl.textContent = hasKey ? 'Active' : 'No Key Set';
  statusEl.classList.toggle('chip-active', hasKey);
  statusEl.classList.toggle('chip-inactive', !hasKey);
  if (inputEl && hasKey && !inputEl.value) {
    inputEl.value = state.geminiApiKey;
  }
  updateSidebarSummaries();
}

async function checkLlmStatus() {
  if (state.capabilities && state.capabilities.mode === 'static_showcase') {
    return;
  }
  try {
    const res = await fetch('/api/config/llm-status', {
      headers: getAuthHeaders(),
    });
    if (res.ok) {
      const data = await safeParseJson(res);
      const geminiConfigured = Boolean(
        data.providers && data.providers.gemini && (data.providers.gemini.configured || data.providers.gemini.available)
      );
      state.serverGeminiConfigured = geminiConfigured;
      const statusEl = document.getElementById('gemini-key-status');
      if (statusEl && geminiConfigured && !state.geminiApiKey) {
        statusEl.textContent = 'Server Config';
        statusEl.classList.add('chip-active');
        statusEl.classList.remove('chip-inactive');
      }
      renderComposerModelBar();
    }
  } catch (err) {
    console.warn('LLM status check unavailable:', err);
  }
}

function resolveDemoPersonaUser(personaKey = 'admin_default') {
  const creds = DEMO_PERSONAS[personaKey] || DEMO_PERSONAS.admin_default;
  const email = creds.email;
  const org_id = email.includes('tenant_b') ? 'tenant_b' : 'default_org';
  let role = 'ADMIN';
  if (email.startsWith('manager')) role = 'MANAGER';
  else if (email.startsWith('analyst')) role = 'ANALYST';
  else if (email.startsWith('viewer')) role = 'VIEWER';
  const clearances =
    role === 'ADMIN' || role === 'MANAGER'
      ? ['PUBLIC', 'ORG', 'RESTRICTED']
      : role === 'ANALYST'
        ? ['PUBLIC', 'ORG']
        : ['PUBLIC'];
  return {
    id: `open-${role.toLowerCase()}-${org_id}`,
    email,
    org_id,
    role,
    clearances,
  };
}

function activateOpenSession(user, personaKey = null, statusLabel = 'Connected') {
  state.currentUser = user;

  const loginGate = document.getElementById('login-gate-overlay');
  if (loginGate) loginGate.classList.add('hidden');

  setConnectionStatus(true, statusLabel);
  updateActiveUserBadge(user);
  applyRolePermissions(user);

  const matchedKey =
    personaKey ||
    Object.keys(DEMO_PERSONAS).find((k) => DEMO_PERSONAS[k].email === user.email) ||
    null;

  if (matchedKey) {
    document.querySelectorAll('.persona-btn[data-persona]').forEach((b) => {
      b.classList.toggle('active', b.dataset.persona === matchedKey);
    });
  }
}

async function loginPersona(personaKey) {
  const credentials = DEMO_PERSONAS[personaKey];
  if (!credentials) return;

  abortActiveQuery();
  clearAllPollingIntervals();

  // Highlight selected persona button immediately for responsive feedback
  const personaBtns = document.querySelectorAll('.persona-btn[data-persona]');
  personaBtns.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.persona === personaKey);
  });
  const profileDrawer = document.getElementById('profile-drawer');
  if (profileDrawer) {
    profileDrawer.classList.add('hidden');
  }

  const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
  if (isCloudShowcase() || !authEnforced) {
    safeStorageRemove('rag_access_token');
    state.token = null;
    const statusLabel = isCloudShowcase() ? 'Cloud Showcase' : 'Open Access';
    activateOpenSession(resolveDemoPersonaUser(personaKey), personaKey, statusLabel);
    renderChatEmptyState(
      `Active persona: <strong>${escapeHtml(credentials.label)}</strong> · Tenant <code>${escapeHtml(state.currentUser.org_id)}</code> · Tier <code>${escapeHtml(state.currentUser.role)}</code>.`
    );
    await loadDocumentCatalog();
    if (typeof ChatSessionController !== 'undefined' && ChatSessionController.canUseSessions && ChatSessionController.canUseSessions()) {
      await ChatSessionController.syncSession();
    }
    return;
  }

  try {
    let res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        email: credentials.email,
        password: credentials.password,
      }),
    });

    // Auto-seed demo accounts on fresh database if 401 returned
    if (res.status === 401) {
      await fetch('/api/auth/seed', { method: 'POST' });
      res = await fetch('/api/auth/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email: credentials.email,
          password: credentials.password,
        }),
      });
    }

    const data = await safeParseJson(res);
    if (!res.ok || !data || !data.user) {
      if (isStrictAuthFailure(res)) {
        setConnectionStatus(false, 'Auth Error');
        return;
      }
      // Static edge 404 or open-access fallback: switch persona cleanly without auth blocking
      state.token = null;
      activateOpenSession(
        resolveDemoPersonaUser(personaKey),
        personaKey,
        state.capabilities.auth_enabled ? 'Connected' : 'Open Access'
      );
      await loadDocumentCatalog();
      return;
    }

    state.token = data.access_token;

    const rememberCb = document.getElementById('login-remember-me');
    if (!rememberCb || rememberCb.checked || safeStorageGet('rag_access_token')) {
      safeStorageSet('rag_access_token', data.access_token);
    }

    activateOpenSession(
      data.user,
      personaKey,
      isCloudShowcase() ? 'Cloud Showcase' : 'Connected'
    );

    // Visually indicate tenant context switch in workspace
    renderChatEmptyState(
      `Active persona: <strong>${escapeHtml(credentials.label)}</strong> · Tenant <code>${escapeHtml(state.currentUser.org_id)}</code> · Tier <code>${escapeHtml(state.currentUser.role)}</code>.`
    );

    await loadDocumentCatalog();

    if (typeof ChatSessionController !== 'undefined' && ChatSessionController.syncSession) {
      await ChatSessionController.syncSession();
    }

    const drawer = document.getElementById('metrics-drawer');
    if (drawer && !drawer.classList.contains('hidden')) {
      await loadMetrics();
    }
  } catch (err) {
    console.error('Persona login error:', err);
    setConnectionStatus(false, 'Offline');
  }
}

// ---------------------------------------------------------------------------
// 5. ASYNC 202 INGESTION POLLING & DOCUMENT CATALOG MANAGER
// ---------------------------------------------------------------------------
function updateUploadProgressUI(percent, message, isError = false, isSuccess = false) {
  const statusCard = document.getElementById('upload-status-card');
  const progressBar = document.getElementById('upload-progress-bar');
  const progressPercent = document.getElementById('upload-progress-percent');
  const statusText = document.getElementById('upload-status-text');

  if (statusCard) {
    statusCard.classList.remove('hidden');
  }
  const clamped = Math.max(0, Math.min(100, Math.round(percent)));
  if (progressBar) {
    progressBar.style.width = `${clamped}%`;
  }
  if (progressPercent) {
    progressPercent.textContent = `${clamped}%`;
  }
  if (statusText) {
    statusText.textContent = message;
    statusText.classList.toggle('text-error', Boolean(isError));
    statusText.classList.toggle('text-success', Boolean(isSuccess));
  }
}

function show429CooldownBanner(seconds) {
  const banner = document.getElementById('upload-cooldown-banner');
  const textEl = document.getElementById('upload-cooldown-text');
  const statusCard = document.getElementById('upload-status-card');
  if (!banner || !textEl) return;
  if (statusCard) statusCard.classList.remove('hidden');
  banner.classList.remove('hidden');

  if (state.cooldownCountdownTimer) {
    clearInterval(state.cooldownCountdownTimer);
  }

  let remaining = Math.max(1, Math.round(seconds));
  textEl.textContent = `Rate limit cooldown · resuming in ${remaining}s...`;

  state.cooldownCountdownTimer = setInterval(() => {
    remaining -= 1;
    if (remaining <= 0) {
      clearInterval(state.cooldownCountdownTimer);
      state.cooldownCountdownTimer = null;
      banner.classList.add('hidden');
    } else {
      textEl.textContent = `Rate limit cooldown · resuming in ${remaining}s...`;
    }
  }, 1000);
}

function hide429CooldownBanner() {
  if (state.cooldownCountdownTimer) {
    clearInterval(state.cooldownCountdownTimer);
    state.cooldownCountdownTimer = null;
  }
  const banner = document.getElementById('upload-cooldown-banner');
  if (banner) banner.classList.add('hidden');
}

function renderUploadQueueUI() {
  const statusCard = document.getElementById('upload-status-card');
  const queueList = document.getElementById('upload-queue-list');
  const progressBar = document.getElementById('upload-progress-bar');
  const progressPercent = document.getElementById('upload-progress-percent');
  const statusText = document.getElementById('upload-status-text');

  const jobs = Object.values(state.uploadQueue);
  if (jobs.length === 0) return;

  if (statusCard) statusCard.classList.remove('hidden');

  // Identify active (PROCESSING) job or highest priority PENDING job
  const activeJob =
    jobs.find((j) => (j.status || '').toUpperCase() === 'PROCESSING') ||
    jobs.find((j) => (j.status || '').toUpperCase() === 'PENDING') ||
    jobs[jobs.length - 1];

  if (activeJob) {
    const pct = Math.max(0, Math.min(100, Math.round(activeJob.pct || 0)));
    if (progressBar) progressBar.style.width = `${pct}%`;
    if (progressPercent) progressPercent.textContent = `${pct}%`;
    if (statusText) {
      const st = (activeJob.status || 'PENDING').toUpperCase();
      const isErr = st === 'FAILED';
      const isDone = st === 'COMPLETED';
      statusText.classList.toggle('text-error', isErr);
      statusText.classList.toggle('text-success', isDone);

      if (isDone) {
        const allDone = jobs.every((j) => (j.status || '').toUpperCase() === 'COMPLETED');
        statusText.textContent = allDone
          ? `Indexed all ${jobs.length} document(s)`
          : `Indexed · ${activeJob.filename} (${activeJob.chunks_created || 0} chunks)`;
      } else if (isErr) {
        statusText.textContent = `Failed: ${activeJob.error_message || 'Ingestion failed'}`;
      } else if (st === 'PROCESSING') {
        const pInfo = activeJob.total_pages > 0
          ? ` (p.${activeJob.processed_pages || 0}/${activeJob.total_pages} · ${pct}%)`
          : ` · ${pct}%`;
        statusText.textContent = `Indexing · ${activeJob.filename}${pInfo}`;
      } else {
        const qPos = activeJob.queue_position ? ` #${activeJob.queue_position}` : '';
        statusText.textContent = `Queued${qPos} · ${activeJob.filename}`;
      }
    }
  }

  if (!queueList) return;
  queueList.innerHTML = '';

  jobs.forEach((j) => {
    const item = document.createElement('div');
    item.className = 'queue-item-card';

    const titleSpan = document.createElement('span');
    titleSpan.className = 'queue-item-title';
    titleSpan.title = j.filename;
    titleSpan.textContent = j.filename;

    const badge = document.createElement('span');
    badge.className = 'queue-badge';
    const st = (j.status || 'PENDING').toUpperCase();

    if (st === 'PROCESSING') {
      badge.classList.add('queue-badge-processing');
      const pInfo = j.total_pages > 0 ? ` p.${j.processed_pages || 0}/${j.total_pages}` : '';
      badge.textContent = `Indexing${pInfo}`;
    } else if (st === 'COMPLETED') {
      badge.classList.add('queue-badge-completed');
      badge.textContent = j.isDeduplicated ? 'Dedup' : 'Indexed';
    } else if (st === 'FAILED') {
      badge.classList.add('queue-badge-failed');
      badge.textContent = 'Failed';
    } else {
      badge.classList.add('queue-badge-waiting');
      const qPos = j.queue_position ? ` #${j.queue_position}` : '';
      badge.textContent = `Queued${qPos}`;
    }

    item.appendChild(titleSpan);
    item.appendChild(badge);
    queueList.appendChild(item);
  });
}

function getSelectedAllowedRoles() {
  const fieldset = document.getElementById('doc-roles');
  if (!fieldset) return 'ADMIN,MANAGER,ANALYST,VIEWER';
  const checked = Array.from(fieldset.querySelectorAll('input[type="checkbox"]:checked')).map(
    (cb) => cb.value
  );
  if (!checked.includes('ADMIN')) {
    checked.unshift('ADMIN');
  }
  return checked.join(',');
}

const MAX_POLL_ATTEMPTS = 240;
const MAX_CONSECUTIVE_POLL_ERRORS = 5;

function startJobPolling(jobId) {
  if (!jobId) return;

  // Clear any existing timer/abort controller for this jobId
  if (state.pollingTimeouts[jobId]) {
    clearTimeout(state.pollingTimeouts[jobId]);
    delete state.pollingTimeouts[jobId];
  }
  if (state.pollingIntervals[jobId]) {
    clearInterval(state.pollingIntervals[jobId]);
    delete state.pollingIntervals[jobId];
  }
  if (state.pollingAbortControllers[jobId]) {
    try {
      state.pollingAbortControllers[jobId].abort();
    } catch (_err) {}
    delete state.pollingAbortControllers[jobId];
  }

  const pollStartTime = Date.now();
  let pollAttempts = 0;
  let consecutiveErrors = 0;

  const pollIteration = async () => {
    pollAttempts += 1;
    if (pollAttempts > MAX_POLL_ATTEMPTS) {
      delete state.pollingTimeouts[jobId];
      delete state.pollingAbortControllers[jobId];
      if (state.uploadQueue[jobId]) {
        state.uploadQueue[jobId].status = 'FAILED';
        state.uploadQueue[jobId].error_message = 'Polling timeout: Ingestion exceeded wait window';
      }
      renderUploadQueueUI();
      return;
    }

    const pollCtrl = new AbortController();
    state.pollingAbortControllers[jobId] = pollCtrl;

    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        headers: getAuthHeaders(),
        signal: pollCtrl.signal,
      });

      // Automatic 429 Cooldown Recovery
      if (res.status === 429) {
        const retryAfterSec = parseInt(res.headers.get('Retry-After') || '5', 10) || 5;
        show429CooldownBanner(retryAfterSec);
        state.pollingTimeouts[jobId] = setTimeout(pollIteration, (retryAfterSec + 1) * 1000);
        return;
      }

      if (!res.ok) {
        consecutiveErrors += 1;
        if (consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
          delete state.pollingTimeouts[jobId];
          const errData = await safeParseJson(res);
          if (state.uploadQueue[jobId]) {
            state.uploadQueue[jobId].status = 'FAILED';
            state.uploadQueue[jobId].error_message = formatHttpError(res, errData, 'Status check failed');
          }
          renderUploadQueueUI();
          return;
        }
        // Retry shortly
        state.pollingTimeouts[jobId] = setTimeout(pollIteration, 2000);
        return;
      }

      consecutiveErrors = 0;
      hide429CooldownBanner();
      const job = await safeParseJson(res);
      const status = (job.status || 'PENDING').toUpperCase();

      let pct = 15;
      if (typeof job.progress === 'number') {
        pct = Math.round(job.progress * 100);
      } else if (status === 'COMPLETED') {
        pct = 100;
      } else if (job.total_pages && job.total_pages > 0) {
        pct = Math.min(95, Math.max(15, Math.round(((job.processed_pages || 0) / job.total_pages) * 100)));
      } else if (status === 'PROCESSING') {
        pct = 50;
      }

      // Update uploadQueue state
      if (!state.uploadQueue[jobId]) {
        state.uploadQueue[jobId] = { id: jobId, filename: job.filename || 'document.pdf' };
      }
      state.uploadQueue[jobId].status = status;
      state.uploadQueue[jobId].current_stage = job.current_stage || status;
      state.uploadQueue[jobId].queue_position = job.queue_position;
      state.uploadQueue[jobId].processed_pages = job.processed_pages || 0;
      state.uploadQueue[jobId].total_pages = job.total_pages || 0;
      state.uploadQueue[jobId].chunks_created = job.chunks_created || 0;
      state.uploadQueue[jobId].pct = pct;

      renderUploadQueueUI();

      if (status === 'COMPLETED') {
        delete state.pollingTimeouts[jobId];
        await loadDocumentCatalog();
        return;
      }

      if (status === 'FAILED') {
        delete state.pollingTimeouts[jobId];
        state.uploadQueue[jobId].error_message = job.error_message || 'Ingestion failed';
        renderUploadQueueUI();
        return;
      }

      // Adaptive Progressive Polling:
      // 1000ms for first 5s -> 2000ms up to 30s -> 3500ms after 30s
      const elapsedMs = Date.now() - pollStartTime;
      let nextDelayMs = 1000;
      if (elapsedMs > 30000) {
        nextDelayMs = 3500;
      } else if (elapsedMs > 5000) {
        nextDelayMs = 2000;
      }

      state.pollingTimeouts[jobId] = setTimeout(pollIteration, nextDelayMs);
    } catch (err) {
      if (err && err.name === 'AbortError') {
        delete state.pollingAbortControllers[jobId];
        return;
      }
      consecutiveErrors += 1;
      console.error('Job polling error:', err);
      if (consecutiveErrors >= MAX_CONSECUTIVE_POLL_ERRORS) {
        delete state.pollingTimeouts[jobId];
        if (state.uploadQueue[jobId]) {
          state.uploadQueue[jobId].status = 'FAILED';
          state.uploadQueue[jobId].error_message = 'Connection lost during polling';
        }
        renderUploadQueueUI();
      } else {
        state.pollingTimeouts[jobId] = setTimeout(pollIteration, 2500);
      }
    }
  };

  // Schedule first poll
  state.pollingTimeouts[jobId] = setTimeout(pollIteration, 400);
}

function getSupportedShowcaseFileType(file) {
  const name = (file && file.name ? file.name : '').toLowerCase();
  const type = (file && file.type ? file.type : '').toLowerCase();
  if (type === 'application/pdf' || name.endsWith('.pdf')) return 'pdf';
  if (type === 'text/markdown' || name.endsWith('.md')) return 'md';
  if (type === 'text/plain' || name.endsWith('.txt')) return 'txt';
  return null;
}

async function computeSha256Hex(arrayBuffer) {
  if (typeof crypto !== 'undefined' && crypto.subtle && typeof crypto.subtle.digest === 'function') {
    const hashBuf = await crypto.subtle.digest('SHA-256', arrayBuffer);
    return Array.from(new Uint8Array(hashBuf))
      .map((b) => b.toString(16).padStart(2, '0'))
      .join('');
  }
  const bytes = new Uint8Array(arrayBuffer);
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < bytes.length; i += 1) {
    h1 = Math.imul(h1 ^ bytes[i], 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ bytes[i], 0x85ebca6b) >>> 0;
  }
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}${bytes.length.toString(16).padStart(8, '0')}`;
}

function bytesToLatin1(bytes) {
  const chunkSize = 0x8000;
  let out = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    out += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
  }
  return out;
}

function decodeByteArrayToText(bytes) {
  if (!bytes || bytes.length === 0) return '';
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch (_) {
    try {
      return new TextDecoder('windows-1252').decode(bytes);
    } catch (_) {
      return bytesToLatin1(bytes);
    }
  }
}

async function inflatePdfBytes(rawBytes) {
  if (typeof DecompressionStream === 'undefined') return null;
  for (const format of ['deflate', 'deflate-raw']) {
    try {
      const stream = new Blob([rawBytes]).stream().pipeThrough(new DecompressionStream(format));
      const buf = await new Response(stream).arrayBuffer();
      return new Uint8Array(buf);
    } catch (_) {
      // Try raw deflate stream if zlib wrapper header is missing
    }
  }
  return null;
}

function decodeHexToUnicode(hex) {
  const clean = String(hex || '').replace(/[^0-9A-Fa-f]/g, '');
  if (!clean) return '';
  if (clean.length === 4 || clean.toUpperCase().startsWith('FEFF')) {
    const start = clean.toUpperCase().startsWith('FEFF') ? 4 : 0;
    let out = '';
    for (let i = start; i + 3 < clean.length; i += 4) {
      const code = parseInt(clean.slice(i, i + 4), 16);
      if (code > 0) out += String.fromCharCode(code);
    }
    if (out) return out;
  }
  const len = Math.floor(clean.length / 2);
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i += 1) {
    bytes[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return decodeByteArrayToText(bytes);
}

function parseToUnicodeCmap(cmapText, cmap) {
  const bfcharBlocks = cmapText.matchAll(/beginbfchar([\s\S]*?)endbfchar/g);
  for (const blk of bfcharBlocks) {
    const pairs = blk[1].matchAll(/<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>/g);
    for (const p of pairs) {
      cmap.set(p[1].toUpperCase(), decodeHexToUnicode(p[2]));
    }
  }
  const bfrangeBlocks = cmapText.matchAll(/beginbfrange([\s\S]*?)endbfrange/g);
  for (const blk of bfrangeBlocks) {
    const lines = blk[1].split(/\r?\n/);
    for (const line of lines) {
      const m = line.match(/<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>/);
      if (!m) continue;
      const start = parseInt(m[1], 16);
      const end = parseInt(m[2], 16);
      let dst = parseInt(m[3], 16);
      const width = m[1].length;
      if (Number.isFinite(start) && Number.isFinite(end) && end >= start && end - start <= 512) {
        for (let code = start; code <= end; code += 1, dst += 1) {
          cmap.set(code.toString(16).toUpperCase().padStart(width, '0'), String.fromCodePoint(dst));
        }
      }
    }
  }
}

function decodePdfLiteralString(raw) {
  const bytes = [];
  for (let i = 0; i < raw.length; i += 1) {
    const ch = raw[i];
    if (ch === '\\' && i + 1 < raw.length) {
      const next = raw[i + 1];
      if (next === 'n') { bytes.push(10); i += 1; continue; }
      if (next === 'r') { bytes.push(13); i += 1; continue; }
      if (next === 't') { bytes.push(9); i += 1; continue; }
      if (next === 'b') { bytes.push(8); i += 1; continue; }
      if (next === 'f') { bytes.push(12); i += 1; continue; }
      if (next === '\r' && raw[i + 2] === '\n') { i += 2; continue; }
      if (next === '\n' || next === '\r') { i += 1; continue; }
      if (/[0-7]/.test(next)) {
        const oct = raw.slice(i + 1, i + 4).match(/^[0-7]{1,3}/)[0];
        bytes.push(parseInt(oct, 8) & 0xff);
        i += oct.length;
        continue;
      }
      bytes.push(next.charCodeAt(0) & 0xff);
      i += 1;
      continue;
    }
    bytes.push(ch.charCodeAt(0) & 0xff);
  }
  return decodeByteArrayToText(new Uint8Array(bytes));
}

function decodePdfHexString(hexRaw, cmap) {
  const clean = String(hexRaw || '').replace(/[^0-9A-Fa-f]/g, '');
  if (!clean) return '';
  if (clean.toUpperCase().startsWith('FEFF')) {
    return decodeHexToUnicode(clean);
  }
  if (cmap && cmap.size > 0 && clean.length >= 4 && clean.length % 4 === 0) {
    const tokens = [];
    let matched = 0;
    for (let i = 0; i < clean.length; i += 4) {
      const k = clean.slice(i, i + 4).toUpperCase();
      tokens.push(k);
      if (cmap.has(k)) matched += 1;
    }
    if (tokens.length > 0 && matched / tokens.length >= 0.75) {
      return tokens.map((k) => cmap.get(k) ?? decodeHexToUnicode(k)).join('');
    }
  }
  const byteLen = Math.floor(clean.length / 2);
  const bytes = new Uint8Array(byteLen);
  for (let i = 0; i < byteLen; i += 1) {
    bytes[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return decodeByteArrayToText(bytes);
}

function extractTextFromContentStream(streamStr, cmap) {
  let i = 0;
  const len = streamStr.length;
  const operands = [];
  let inArray = false;
  let arrayItems = [];
  let inText = false;
  let hadTextOps = false;
  let out = '';

  const pushToken = (tok) => {
    if (inArray) arrayItems.push(tok);
    else operands.push(tok);
  };
  const decodeTok = (tok) => {
    if (!tok) return '';
    if (tok.type === 'str') return decodePdfLiteralString(tok.value);
    if (tok.type === 'hex') return decodePdfHexString(tok.value, cmap);
    return '';
  };
  const ensureGap = (sep = ' ') => {
    if (out.length > 0 && !/\s$/.test(out)) out += sep;
  };

  while (i < len) {
    const ch = streamStr[i];
    if (/\s/.test(ch)) {
      i += 1;
      continue;
    }
    if (ch === '%') {
      const nl = streamStr.indexOf('\n', i);
      i = nl === -1 ? len : nl + 1;
      continue;
    }
    if (ch === '(') {
      let depth = 1;
      let start = i + 1;
      let j = start;
      while (j < len && depth > 0) {
        const c = streamStr[j];
        if (c === '\\') { j += 2; continue; }
        if (c === '(') depth += 1;
        else if (c === ')') depth -= 1;
        j += 1;
      }
      pushToken({ type: 'str', value: streamStr.slice(start, depth === 0 ? j - 1 : j) });
      i = j;
      continue;
    }
    if (ch === '<') {
      if (streamStr[i + 1] === '<') { i += 2; continue; }
      const end = streamStr.indexOf('>', i + 1);
      if (end === -1) break;
      pushToken({ type: 'hex', value: streamStr.slice(i + 1, end) });
      i = end + 1;
      continue;
    }
    if (ch === '>' && streamStr[i + 1] === '>') {
      i += 2;
      continue;
    }
    if (ch === '[') {
      inArray = true;
      arrayItems = [];
      i += 1;
      continue;
    }
    if (ch === ']') {
      inArray = false;
      operands.push({ type: 'arr', items: arrayItems });
      arrayItems = [];
      i += 1;
      continue;
    }
    if (ch === '/') {
      let j = i + 1;
      while (j < len && !/[\s()<>\[\]{}%/]/.test(streamStr[j])) j += 1;
      pushToken({ type: 'name', value: streamStr.slice(i + 1, j) });
      i = j;
      continue;
    }
    if ((ch >= '0' && ch <= '9') || ch === '-' || ch === '+' || ch === '.') {
      let j = i + 1;
      while (j < len && /[0-9.]/.test(streamStr[j])) j += 1;
      const numVal = parseFloat(streamStr.slice(i, j));
      pushToken({ type: 'num', value: Number.isFinite(numVal) ? numVal : 0 });
      i = j;
      continue;
    }
    if (/[A-Za-z*'"]/.test(ch)) {
      let j = i + 1;
      while (j < len && /[A-Za-z0-9*'"]/.test(streamStr[j])) j += 1;
      const op = streamStr.slice(i, j);
      i = j;
      if (op === 'BT') {
        inText = true;
        operands.length = 0;
      } else if (op === 'ET') {
        inText = false;
        ensureGap('\n');
        operands.length = 0;
      } else if (op === 'Tj' || op === "'" || op === '"') {
        if (op === "'" || op === '"') ensureGap('\n');
        const tok = operands[operands.length - 1];
        const decoded = decodeTok(tok);
        if (decoded) {
          out += decoded;
          hadTextOps = true;
        }
        operands.length = 0;
      } else if (op === 'TJ') {
        const tok = operands[operands.length - 1];
        if (tok && tok.type === 'arr') {
          for (const item of tok.items) {
            if (item.type === 'num' && item.value <= -120) {
              ensureGap(' ');
            } else if (item.type === 'str' || item.type === 'hex') {
              const decoded = decodeTok(item);
              if (decoded) {
                out += decoded;
                hadTextOps = true;
              }
            }
          }
        }
        operands.length = 0;
      } else if (op === 'Td' || op === 'TD' || op === 'Tm' || op === 'T*') {
        if (inText) ensureGap(' ');
        operands.length = 0;
      } else {
        operands.length = 0;
      }
      continue;
    }
    i += 1;
  }

  return {
    text: out.replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim(),
    hadTextOps,
  };
}

function isReadablePdfText(text) {
  if (!text || text.length < 3) return false;
  const alnum = (text.match(/[A-Za-z0-9]/g) || []).length;
  if (alnum < 2) return false;
  const printable = (text.match(/[\x20-\x7E\n\r\t\u00A0-\u024F]/g) || []).length;
  return printable / text.length >= 0.72;
}

function extractPdfPageContentRefs(latin1Text) {
  const pages = [];
  const pageRegex = /\/Type\s*\/Page(?![A-Za-z])/g;
  let m;
  while ((m = pageRegex.exec(latin1Text)) !== null) {
    const objStart = latin1Text.lastIndexOf('<<', m.index);
    const objEnd = latin1Text.indexOf('endobj', m.index);
    if (objStart === -1 || objEnd === -1 || objEnd - objStart > 4000) continue;
    const body = latin1Text.slice(objStart, objEnd);
    const arrMatch = body.match(/\/Contents\s*\[([\d\sR]+)\]/);
    const singleMatch = body.match(/\/Contents\s+(\d+)\s+\d+\s+R/);
    const refs = [];
    if (arrMatch) {
      for (const rm of arrMatch[1].matchAll(/(\d+)\s+\d+\s+R/g)) refs.push(rm[1]);
    } else if (singleMatch) {
      refs.push(singleMatch[1]);
    }
    if (refs.length > 0) pages.push(refs);
  }
  return pages;
}

async function extractPdfTextPages(uint8Array) {
  const latin1 = bytesToLatin1(uint8Array);
  if (/\/Encrypt(?:\s+\d+\s+\d+\s+R|\s*<<)/.test(latin1)) {
    return {
      error: 'Encrypted PDF cannot be parsed in-browser; upload an unencrypted .pdf, .txt, or .md file.',
    };
  }

  const streamEntries = [];
  let cursor = 0;
  while (cursor < latin1.length) {
    const pos = latin1.indexOf('stream', cursor);
    if (pos === -1) break;
    const prevCh = pos > 0 ? latin1[pos - 1] : '\n';
    if (/[A-Za-z0-9\/_-]/.test(prevCh)) {
      cursor = pos + 6;
      continue;
    }

    let dataStart = -1;
    if (latin1[pos + 6] === '\r' && latin1[pos + 7] === '\n') dataStart = pos + 8;
    else if (latin1[pos + 6] === '\n' || latin1[pos + 6] === '\r') dataStart = pos + 7;
    else {
      cursor = pos + 6;
      continue;
    }

    let dictEnd = pos - 1;
    while (dictEnd >= 0 && /\s/.test(latin1[dictEnd])) dictEnd -= 1;
    let dictStr = '';
    let dictStart = dictEnd;
    if (dictEnd >= 1 && latin1[dictEnd] === '>' && latin1[dictEnd - 1] === '>') {
      let depth = 1;
      let scan = dictEnd - 2;
      const minScan = Math.max(0, dictEnd - 2500);
      while (scan >= minScan && depth > 0) {
        if (latin1[scan] === '>' && latin1[scan - 1] === '>') { depth += 1; scan -= 2; continue; }
        if (latin1[scan] === '<' && latin1[scan - 1] === '<') { depth -= 1; dictStart = scan - 1; scan -= 2; continue; }
        scan -= 1;
      }
      dictStr = latin1.slice(dictStart, dictEnd + 1);
    }

    const headerPrefix = latin1.slice(Math.max(0, dictStart - 40), dictStart);
    const objMatch = headerPrefix.match(/(\d+)\s+\d+\s+obj\s*$/);
    const objId = objMatch ? objMatch[1] : null;

    let dataEnd = -1;
    const lenMatch = dictStr.match(/\/Length\s+(\d+)(?!\s+\d+\s+R)/);
    if (lenMatch) {
      const declaredLen = parseInt(lenMatch[1], 10);
      if (declaredLen >= 0 && dataStart + declaredLen <= latin1.length) {
        const after = latin1.slice(dataStart + declaredLen, dataStart + declaredLen + 20);
        if (/^\s*endstream/.test(after)) dataEnd = dataStart + declaredLen;
      }
    }
    if (dataEnd === -1) {
      const endPos = latin1.indexOf('endstream', dataStart);
      if (endPos === -1) break;
      dataEnd = endPos;
      if (dataEnd > dataStart && latin1[dataEnd - 1] === '\n') dataEnd -= 1;
      if (dataEnd > dataStart && latin1[dataEnd - 1] === '\r') dataEnd -= 1;
      cursor = endPos + 9;
    } else {
      cursor = dataEnd + 9;
    }

    const isBinaryAsset =
      /\/Subtype\s*\/Image(?![A-Za-z])/.test(dictStr) ||
      /\/(DCTDecode|JPXDecode|JBIG2Decode|CCITTFaxDecode)/.test(dictStr) ||
      /\/Length1\b/.test(dictStr) ||
      /\/Type\s*\/XRef(?![A-Za-z])/.test(dictStr) ||
      /\/Subtype\s*\/(Type1C|CIDFontType0C|OpenType)/.test(dictStr);
    if (isBinaryAsset) continue;

    const rawBytes = uint8Array.subarray(dataStart, dataEnd);
    const isFlate = /\/FlateDecode/.test(dictStr);
    let streamText = '';
    if (isFlate) {
      const inflated = await inflatePdfBytes(rawBytes);
      if (!inflated) continue;
      streamText = bytesToLatin1(inflated);
    } else {
      streamText = bytesToLatin1(rawBytes);
    }
    streamEntries.push({ objId, text: streamText });
  }

  const cmap = new Map();
  for (const entry of streamEntries) {
    if (entry.text.includes('beginbfchar') || entry.text.includes('beginbfrange')) {
      parseToUnicodeCmap(entry.text, cmap);
    }
  }

  const textByObjId = new Map();
  const sequentialTexts = [];
  for (const entry of streamEntries) {
    const { text, hadTextOps } = extractTextFromContentStream(entry.text, cmap);
    if (hadTextOps && isReadablePdfText(text)) {
      sequentialTexts.push(text);
      if (entry.objId) {
        const prev = textByObjId.get(entry.objId) || '';
        textByObjId.set(entry.objId, prev ? `${prev}\n${text}` : text);
      }
    }
  }

  const pageRefs = extractPdfPageContentRefs(latin1);
  let pages = [];
  if (pageRefs.length > 0 && textByObjId.size > 0) {
    pages = pageRefs
      .map((refs) =>
        refs
          .map((rid) => textByObjId.get(rid) || '')
          .filter(Boolean)
          .join('\n')
          .trim()
      )
      .filter(Boolean);
  }
  if (pages.length === 0) {
    pages = sequentialTexts;
  }

  if (pages.length === 0) {
    return {
      error:
        'No extractable text found (scanned or image-only PDF). Upload a text-based .pdf, .txt, or .md file, or run local backend with EasyOCR.',
    };
  }
  return { pages };
}

function splitPlainTextToPages(text, pageCharLimit = 2200) {
  const normalized = String(text || '').replace(/\r\n?/g, '\n').trim();
  if (!normalized) return [];
  if (normalized.length <= pageCharLimit) return [normalized];

  const paragraphs = normalized.split(/\n{2,}/);
  const pages = [];
  let buf = '';
  for (const para of paragraphs) {
    const piece = para.trim();
    if (!piece) continue;
    if (buf && buf.length + piece.length + 2 > pageCharLimit) {
      pages.push(buf);
      buf = piece;
    } else {
      buf = buf ? `${buf}\n\n${piece}` : piece;
    }
  }
  if (buf) pages.push(buf);
  return pages.length > 0 ? pages : [normalized];
}

async function extractShowcaseFilePages(file, arrayBuffer) {
  const kind = getSupportedShowcaseFileType(file);
  if (!kind) {
    return { error: 'Unsupported file type. Upload .pdf, .txt, or .md files.' };
  }
  if (arrayBuffer.byteLength === 0) {
    return { error: 'File is empty (0 bytes).' };
  }
  if (kind === 'txt' || kind === 'md') {
    const rawText = new TextDecoder('utf-8', { fatal: false }).decode(new Uint8Array(arrayBuffer));
    const pages = splitPlainTextToPages(rawText);
    if (pages.length === 0) {
      return { error: 'Document contains no readable text.' };
    }
    return { pages };
  }
  return extractPdfTextPages(new Uint8Array(arrayBuffer));
}

function chunkShowcasePages(filename, pages, fileHash, orgId, visibility, allowedRolesStr) {
  const allowedRoles = String(allowedRolesStr || 'ADMIN,MANAGER')
    .split(',')
    .map((r) => r.trim().toUpperCase())
    .filter(Boolean);
  const vis = (visibility || 'ORG').toUpperCase();
  const chunks = [];
  const childTarget = 420;

  pages.forEach((pageText, pIdx) => {
    const pageNum = pIdx + 1;
    const header = `[Document: ${filename} | Page: ${pageNum}]`;
    const parentId = `${fileHash.slice(0, 12)}_p${pageNum}`;
    const cleanPage = String(pageText || '').trim();
    if (!cleanPage) return;

    const parentText = cleanPage.slice(0, 1400);
    let cursor = 0;
    let cIdx = 0;
    while (cursor < cleanPage.length) {
      let end = Math.min(cleanPage.length, cursor + childTarget);
      if (end < cleanPage.length) {
        const spacePos = cleanPage.lastIndexOf(' ', end);
        if (spacePos > cursor + Math.floor(childTarget * 0.5)) end = spacePos;
      }
      const slice = cleanPage.slice(cursor, end).trim();
      if (slice) {
        chunks.push({
          id: `${parentId}_c${cIdx}`,
          pdf: filename,
          file_hash: fileHash,
          page: pageNum,
          page_end: pageNum,
          parent_id: parentId,
          contextual_header: header,
          text: slice,
          parent_text: parentText,
          org_id: orgId,
          visibility: vis,
          allowed_roles: allowedRoles,
        });
        cIdx += 1;
      }
      if (end >= cleanPage.length) break;
      cursor = Math.max(end - 60, cursor + 1);
    }
  });

  const doc = {
    filename,
    file_hash: fileHash,
    total_pages: pages.length,
    page_count: pages.length,
    total_chunks: chunks.length,
    chunk_count: chunks.length,
    visibility: vis,
    org_id: orgId,
    allowed_roles: allowedRoles,
    status: 'COMPLETED',
    browser_uploaded: true,
  };
  return { doc, chunks };
}

async function handleStaticShowcaseFiles(fileList) {
  const validFiles = fileList.filter((f) => Boolean(getSupportedShowcaseFileType(f)));
  if (validFiles.length === 0) {
    updateUploadProgressUI(0, 'Error: Only .pdf, .txt, or .md files are supported.', true, false);
    return;
  }

  const visibilityEl = document.getElementById('doc-visibility');
  const visibility = visibilityEl ? visibilityEl.value : 'ORG';
  const allowedRoles = getSelectedAllowedRoles();
  const orgId = (state.currentUser && state.currentUser.org_id) || 'default_org';

  updateUploadProgressUI(10, `Processing ${validFiles.length} file(s) in-browser...`, false, false);

  validFiles.forEach((file, idx) => {
    const tempKey = `showcase_${Date.now()}_${idx}_${file.name}`;
    file._tempQueueKey = tempKey;
    state.uploadQueue[tempKey] = {
      id: tempKey,
      filename: file.name,
      status: 'PENDING',
      current_stage: 'QUEUED',
      queue_position: idx + 1,
      processed_pages: 0,
      total_pages: 0,
      chunks_created: 0,
      pct: 10,
    };
  });
  renderUploadQueueUI();

  for (const file of validFiles) {
    const tempKey = file._tempQueueKey;
    try {
      const arrayBuffer = await file.arrayBuffer();
      const fileHash = await computeSha256Hex(arrayBuffer);
      const bundle = await getShowcaseBundle();
      if (bundle.documents.some((d) => d.file_hash === fileHash)) {
        delete state.uploadQueue[tempKey];
        state.uploadQueue[`dedup_${file.name}`] = {
          id: `dedup_${file.name}`,
          filename: file.name,
          status: 'COMPLETED',
          current_stage: 'DEDUPLICATED',
          queue_position: null,
          processed_pages: 0,
          total_pages: 0,
          chunks_created: 0,
          pct: 100,
          isDeduplicated: true,
        };
        updateUploadProgressUI(100, `Deduplicated ${file.name} (already indexed).`, false, true);
        renderUploadQueueUI();
        await loadDocumentCatalog();
        continue;
      }

      if (state.uploadQueue[tempKey]) {
        state.uploadQueue[tempKey].status = 'PROCESSING';
        state.uploadQueue[tempKey].current_stage = 'EXTRACTING_TEXT';
        state.uploadQueue[tempKey].pct = 40;
      }
      renderUploadQueueUI();
      updateUploadProgressUI(40, `Extracting text from ${file.name}...`, false, false);

      const extracted = await extractShowcaseFilePages(file, arrayBuffer);
      if (extracted.error || !extracted.pages || extracted.pages.length === 0) {
        const msg = extracted.error || 'Unable to extract readable text from file.';
        if (state.uploadQueue[tempKey]) {
          state.uploadQueue[tempKey].status = 'FAILED';
          state.uploadQueue[tempKey].error_message = msg;
        }
        renderUploadQueueUI();
        updateUploadProgressUI(0, msg, true, false);
        continue;
      }

      const { doc, chunks } = chunkShowcasePages(
        file.name,
        extracted.pages,
        fileHash,
        orgId,
        visibility,
        allowedRoles
      );
      if (!state.showcaseUploads) {
        state.showcaseUploads = { documents: [], chunks: [] };
      }
      state.showcaseUploads.documents.push(doc);
      state.showcaseUploads.chunks.push(...chunks);

      if (state.uploadQueue[tempKey]) {
        state.uploadQueue[tempKey].status = 'COMPLETED';
        state.uploadQueue[tempKey].current_stage = 'COMPLETED';
        state.uploadQueue[tempKey].processed_pages = doc.total_pages;
        state.uploadQueue[tempKey].total_pages = doc.total_pages;
        state.uploadQueue[tempKey].chunks_created = doc.total_chunks;
        state.uploadQueue[tempKey].pct = 100;
      }
      renderUploadQueueUI();
      updateUploadProgressUI(
        100,
        `Indexed ${file.name} (${doc.total_pages}p, ${doc.total_chunks} chunks) in-browser.`,
        false,
        true
      );
      await loadDocumentCatalog();
    } catch (err) {
      console.error('In-browser ingestion error for', file.name, err);
      const errMsg = err && err.message ? err.message : 'Browser extraction failed.';
      if (state.uploadQueue[tempKey]) {
        state.uploadQueue[tempKey].status = 'FAILED';
        state.uploadQueue[tempKey].error_message = errMsg;
      }
      renderUploadQueueUI();
      updateUploadProgressUI(0, errMsg, true, false);
    }
  }
}

async function handleFiles(files) {
  if (!files || !files.length) return;
  toggleAccordionSection(document.getElementById('accordion-ingest'), true);
  if (state.capabilities && state.capabilities.upload_enabled === false) {
    updateUploadProgressUI(
      0,
      'Upload disabled in current mode.',
      true,
      false
    );
    return;
  }
  const fileList = Array.from(files);

  if (isCloudShowcase()) {
    await handleStaticShowcaseFiles(fileList);
    return;
  }

  const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
  if (authEnforced && (!state.currentUser || !['ADMIN', 'MANAGER'].includes((state.currentUser.role || '').toUpperCase()))) {
    updateUploadProgressUI(0, 'Forbidden: ADMIN or MANAGER role required to upload.', true, false);
    return;
  }

  const pdfFiles = fileList.filter(
    (f) => f.type === 'application/pdf' || (f.name && f.name.toLowerCase().endsWith('.pdf'))
  );

  if (pdfFiles.length === 0) {
    updateUploadProgressUI(0, 'Error: Only PDF files are supported.', true, false);
    return;
  }

  const visibilityEl = document.getElementById('doc-visibility');
  const visibility = visibilityEl ? visibilityEl.value : 'ORG';
  const allowedRoles = getSelectedAllowedRoles();

  updateUploadProgressUI(5, `Queueing ${pdfFiles.length} file(s)...`, false, false);

  // Pre-seed queue items in state for immediate responsive feedback
  pdfFiles.forEach((file, idx) => {
    const tempKey = `upload_${Date.now()}_${idx}_${file.name}`;
    file._tempQueueKey = tempKey;
    state.uploadQueue[tempKey] = {
      id: tempKey,
      filename: file.name,
      status: 'PENDING',
      current_stage: 'QUEUED',
      queue_position: idx + 1,
      processed_pages: 0,
      total_pages: 0,
      chunks_created: 0,
      pct: 5,
    };
  });
  renderUploadQueueUI();

  // Sequential upload dispatch to respect concurrency=1 and prevent socket contention
  for (const file of pdfFiles) {
    const tempKey = file._tempQueueKey;
    const formData = new FormData();
    formData.append('file', file);
    formData.append('visibility', visibility);
    formData.append('allowed_roles', allowedRoles);

    try {
      let res = await fetch('/api/upload', {
        method: 'POST',
        headers: getAuthHeaders(),
        body: formData,
      });

      // 429 Cooldown handling on upload
      if (res.status === 429) {
        const retryAfterSec = parseInt(res.headers.get('Retry-After') || '5', 10) || 5;
        show429CooldownBanner(retryAfterSec);
        await new Promise((r) => setTimeout(r, (retryAfterSec + 1) * 1000));
        res = await fetch('/api/upload', {
          method: 'POST',
          headers: getAuthHeaders(),
          body: formData,
        });
      }

      const data = await safeParseJson(res);

      if (!res.ok) {
        if (state.uploadQueue[tempKey]) {
          state.uploadQueue[tempKey].status = 'FAILED';
          state.uploadQueue[tempKey].error_message = formatHttpError(res, data, 'Upload failed');
        }
        renderUploadQueueUI();
        continue;
      }

      if (data.deduplicated === true || data.duplicate === true) {
        delete state.uploadQueue[tempKey];
        state.uploadQueue[`dedup_${file.name}`] = {
          id: `dedup_${file.name}`,
          filename: file.name,
          status: 'COMPLETED',
          current_stage: 'DEDUPLICATED',
          queue_position: null,
          processed_pages: 0,
          total_pages: 0,
          chunks_created: 0,
          pct: 100,
          isDeduplicated: true,
        };
        renderUploadQueueUI();
        await loadDocumentCatalog();
        continue;
      }

      const jobId = data.job_id || data.id;
      if (jobId) {
        delete state.uploadQueue[tempKey];
        state.uploadQueue[jobId] = {
          id: jobId,
          filename: file.name,
          status: data.status || 'PENDING',
          current_stage: data.current_stage || 'QUEUED',
          queue_position: data.queue_position || null,
          processed_pages: 0,
          total_pages: 0,
          chunks_created: 0,
          pct: 15,
        };
        renderUploadQueueUI();
        startJobPolling(jobId);
      } else {
        delete state.uploadQueue[tempKey];
        await loadDocumentCatalog();
      }
    } catch (err) {
      console.error('Upload request error for', file.name, err);
      if (state.uploadQueue[tempKey]) {
        state.uploadQueue[tempKey].status = 'FAILED';
        state.uploadQueue[tempKey].error_message = 'Connection error during upload';
      }
      renderUploadQueueUI();
    }
  }
}

async function deleteDocument(fileHash) {
  if (!fileHash) return;
  if (isCloudShowcase()) {
    if (state.showcaseUploads) {
      state.showcaseUploads.documents = state.showcaseUploads.documents.filter(
        (d) => d.file_hash !== fileHash
      );
      state.showcaseUploads.chunks = state.showcaseUploads.chunks.filter(
        (c) => c.file_hash !== fileHash
      );
    }
    updateUploadProgressUI(100, 'Removed browser-uploaded document from session.', false, true);
    await loadDocumentCatalog();
    return;
  }
  try {
    const res = await fetch(`/api/documents/${encodeURIComponent(fileHash)}`, {
      method: 'DELETE',
      headers: getAuthHeaders(),
    });
    if (res.ok) {
      await loadDocumentCatalog();
    } else {
      const errData = await safeParseJson(res);
      updateUploadProgressUI(0, `Error: ${formatHttpError(res, errData, 'Delete failed')}`, true, false);
    }
  } catch (err) {
    console.error('Failed to delete document:', err);
    updateUploadProgressUI(0, 'Connection error while deleting document', true, false);
  }
}

async function loadStaticBenchmarkIndex() {
  if (state.demoIndex && Array.isArray(state.demoIndex.documents)) {
    return state.demoIndex;
  }
  if (state.demoIndexPromise) {
    return state.demoIndexPromise;
  }
  state.demoIndexPromise = (async () => {
    try {
      const res = await fetch('demo_benchmark_index.json', { cache: 'no-cache' });
      if (!res.ok) return { documents: [], chunks: [] };
      const data = await safeParseJson(res);
      if (data && Array.isArray(data.documents)) {
        state.demoIndex = {
          version: data.version || '3.1.1',
          documents: data.documents,
          chunks: Array.isArray(data.chunks) ? data.chunks : [],
        };
        return state.demoIndex;
      }
    } catch (err) {
      console.warn('Static benchmark index load error:', err);
    } finally {
      state.demoIndexPromise = null;
    }
    return { documents: [], chunks: [] };
  })();
  return state.demoIndexPromise;
}

async function getShowcaseBundle() {
  const base = await loadStaticBenchmarkIndex();
  const uploadedDocs = (state.showcaseUploads && state.showcaseUploads.documents) || [];
  const uploadedChunks = (state.showcaseUploads && state.showcaseUploads.chunks) || [];
  return {
    version: base.version || '3.1.1',
    documents: [...base.documents, ...uploadedDocs],
    chunks: [...base.chunks, ...uploadedChunks],
  };
}

function isDocPermittedForUser(doc, user) {
  const activeUser = user || resolveDemoPersonaUser('admin_default');
  const orgId = activeUser.org_id || 'default_org';
  const roleUpper = (activeUser.role || 'VIEWER').toUpperCase();
  const vis = (doc.visibility || 'ORG').toUpperCase();
  if (vis === 'PUBLIC') return true;
  if (doc.org_id && doc.org_id !== orgId) return false;
  if (vis === 'ORG') return true;
  const allowed = Array.isArray(doc.allowed_roles)
    ? doc.allowed_roles.map((r) => String(r).toUpperCase())
    : [];
  return allowed.includes(roleUpper);
}

function getActiveSelectedFileHashes() {
  if (!state.selectedFileHashes || state.selectedFileHashes.size === 0) return [];
  const validHashes = new Set(
    (state.loadedDocs || []).map((d) => d && d.file_hash).filter(Boolean)
  );
  return Array.from(state.selectedFileHashes).filter((h) => validHashes.has(h)).sort();
}

function reconcileSelectedFileHashes(docs) {
  state.loadedDocs = Array.isArray(docs) ? docs : [];
  if (!state.selectedFileHashes) {
    state.selectedFileHashes = new Set();
    return;
  }
  const validHashes = new Set(state.loadedDocs.map((d) => d && d.file_hash).filter(Boolean));
  for (const h of Array.from(state.selectedFileHashes)) {
    if (!validHashes.has(h)) {
      state.selectedFileHashes.delete(h);
    }
  }
}

function renderComposerFilesStrip() {
  const strip = document.getElementById('composer-files-strip');
  if (!strip) return;

  const docs = state.loadedDocs || [];
  const activeHashes = new Set(getActiveSelectedFileHashes());
  const selectedDocs = docs.filter((d) => d && d.file_hash && activeHashes.has(d.file_hash));
  strip.innerHTML = '';

  if (selectedDocs.length === 0) {
    strip.classList.add('hidden');
    return;
  }

  strip.classList.remove('hidden');
  strip.scrollLeft = 0;

  const removeSvg =
    '<svg class="composer-chip-remove" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<line x1="18" y1="6" x2="6" y2="18"></line><line x1="6" y1="6" x2="18" y2="18"></line></svg>';

  selectedDocs.forEach((doc) => {
    const typeInfo = getDocTypeInfo(doc.filename);
    const chip = document.createElement('button');
    chip.type = 'button';
    chip.className = 'composer-file-chip is-selected';
    chip.dataset.fileHash = doc.file_hash;
    chip.title = `Remove ${doc.filename} from search scope`;
    chip.setAttribute('aria-label', `Remove ${doc.filename} from search scope`);

    chip.innerHTML =
      `<span class="composer-file-icon ${typeInfo.cls}">${typeInfo.svg}</span>` +
      `<span class="composer-file-chip-name">${escapeHtml(doc.filename)}</span>` +
      removeSvg;

    chip.addEventListener('click', () => toggleDocumentScope(doc.file_hash, false));
    strip.appendChild(chip);
  });
}

function updateDocumentScopeUI() {
  const indicator = document.getElementById('doc-scope-indicator');
  const clearBtn = document.getElementById('doc-scope-clear-btn');
  const queryInput = document.getElementById('query-input');
  const activeHashes = getActiveSelectedFileHashes();
  const count = activeHashes.length;

  if (indicator) {
    indicator.textContent = count === 0 ? 'All files' : `${count} selected`;
    indicator.classList.toggle('active', count > 0);
  }
  if (clearBtn) {
    clearBtn.classList.toggle('hidden', count === 0);
  }
  if (queryInput) {
    if (count === 0) {
      queryInput.placeholder = 'Ask about your documents...';
    } else if (count === 1) {
      const targetDoc = (state.loadedDocs || []).find((d) => d.file_hash === activeHashes[0]);
      queryInput.placeholder = targetDoc
        ? `Ask about ${targetDoc.filename}...`
        : 'Ask across 1 selected document...';
    } else {
      queryInput.placeholder = `Ask across ${count} selected documents...`;
    }
  }
  renderComposerFilesStrip();
}

function syncDocumentCardSelectionStyles() {
  const docList = document.getElementById('doc-list');
  if (!docList) return;
  docList.querySelectorAll('.doc-card[data-file-hash]').forEach((card) => {
    const hash = card.dataset.fileHash;
    const isSelected = Boolean(hash && state.selectedFileHashes.has(hash));
    card.classList.toggle('selected', isSelected);
    const cb = card.querySelector('.doc-select-checkbox');
    if (cb && cb.checked !== isSelected) {
      cb.checked = isSelected;
      animateCheckboxElement(cb);
    }
  });
}

function getDocTypeInfo(filename) {
  const lower = String(filename || '').toLowerCase();
  if (lower.endsWith('.pdf')) {
    return {
      label: 'PDF',
      cls: 'doc-type-pdf',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>' +
        '<polyline points="14 2 14 8 20 8"></polyline>' +
        '<path d="M8 16v-4h2a1.5 1.5 0 0 1 0 3H8"></path>' +
        '<path d="M14 16v-4h1.5a1.5 1.5 0 0 1 0 3H14"></path>' +
        '</svg>',
    };
  }
  if (lower.endsWith('.md') || lower.endsWith('.markdown')) {
    return {
      label: 'MD',
      cls: 'doc-type-md',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="3" y="4" width="18" height="16" rx="2"></rect>' +
        '<path d="M7 15V9l3 3 3-3v6"></path>' +
        '<path d="M17 9v6m0 0-2-2m2 2 2-2"></path>' +
        '</svg>',
    };
  }
  if (lower.endsWith('.json')) {
    return {
      label: 'JSON',
      cls: 'doc-type-json',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M8 3H7a2 2 0 0 0-2 2v5a2 2 0 0 1-2 2 2 2 0 0 1 2 2v5a2 2 0 0 0 2 2h1"></path>' +
        '<path d="M16 3h1a2 2 0 0 1 2 2v5a2 2 0 0 0 2 2 2 2 0 0 0-2 2v5a2 2 0 0 1-2 2h-1"></path>' +
        '</svg>',
    };
  }
  if (lower.endsWith('.csv') || lower.endsWith('.tsv')) {
    return {
      label: 'CSV',
      cls: 'doc-type-csv',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<rect x="3" y="3" width="18" height="18" rx="2"></rect>' +
        '<line x1="3" y1="9" x2="21" y2="9"></line>' +
        '<line x1="3" y1="15" x2="21" y2="15"></line>' +
        '<line x1="9" y1="9" x2="9" y2="21"></line>' +
        '</svg>',
    };
  }
  if (lower.endsWith('.yaml') || lower.endsWith('.yml')) {
    return {
      label: 'YAML',
      cls: 'doc-type-yaml',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<line x1="8" y1="6" x2="21" y2="6"></line>' +
        '<line x1="12" y1="12" x2="21" y2="12"></line>' +
        '<line x1="12" y1="18" x2="21" y2="18"></line>' +
        '<circle cx="4" cy="6" r="1.5"></circle>' +
        '<circle cx="8" cy="12" r="1.5"></circle>' +
        '<circle cx="8" cy="18" r="1.5"></circle>' +
        '</svg>',
    };
  }
  if (lower.endsWith('.txt') || lower.endsWith('.log')) {
    return {
      label: 'TXT',
      cls: 'doc-type-txt',
      svg:
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>' +
        '<polyline points="14 2 14 8 20 8"></polyline>' +
        '<line x1="8" y1="13" x2="16" y2="13"></line>' +
        '<line x1="8" y1="17" x2="14" y2="17"></line>' +
        '</svg>',
    };
  }
  return {
    label: 'FILE',
    cls: 'doc-type-generic',
    svg:
      '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
      '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path>' +
      '<polyline points="14 2 14 8 20 8"></polyline>' +
      '</svg>',
  };
}

function getFilteredDocs(docs) {
  const q = (state.docFilterQuery || '').trim().toLowerCase();
  if (!q) return docs;
  return docs.filter((d) => String(d && d.filename ? d.filename : '').toLowerCase().includes(q));
}

function selectAllVisibleDocs() {
  const visible = getFilteredDocs(state.loadedDocs || []);
  visible.forEach((doc) => {
    if (doc && doc.file_hash) {
      state.selectedFileHashes.add(doc.file_hash);
    }
  });
  syncDocumentCardSelectionStyles();
  updateDocumentScopeUI();
}

function toggleDocumentScope(fileHash, forceState = null) {
  if (!fileHash) return;
  const shouldSelect =
    forceState !== null ? Boolean(forceState) : !state.selectedFileHashes.has(fileHash);
  if (shouldSelect) {
    state.selectedFileHashes.add(fileHash);
  } else {
    state.selectedFileHashes.delete(fileHash);
  }
  syncDocumentCardSelectionStyles();
  updateDocumentScopeUI();
}

function clearDocumentScope() {
  state.selectedFileHashes.clear();
  syncDocumentCardSelectionStyles();
  updateDocumentScopeUI();
}

function renderDocumentCards(docs, allowDelete = true) {
  const docList = document.getElementById('doc-list');
  const countEl = document.getElementById('accessible-docs-count');
  if (!docList) return;

  reconcileSelectedFileHashes(docs);
  if (countEl) countEl.textContent = String(docs.length);

  if (docs.length === 0) {
    docList.innerHTML = '<p class="text-dim text-sm">No documents indexed for this tenant.</p>';
    updateDocumentScopeUI();
    return;
  }

  const visibleDocs = getFilteredDocs(docs);
  if (visibleDocs.length === 0) {
    docList.innerHTML = '<p class="text-dim text-sm">No files match current filter.</p>';
    updateDocumentScopeUI();
    return;
  }

  const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
  const staticMode = isCloudShowcase();
  const isAdminRole =
    state.currentUser && (state.currentUser.role || '').toUpperCase() === 'ADMIN';

  docList.innerHTML = '';
  visibleDocs.forEach((doc) => {
    const isSelected = Boolean(doc.file_hash && state.selectedFileHashes.has(doc.file_hash));
    const card = document.createElement('div');
    card.className = isSelected ? 'doc-card selected' : 'doc-card';
    if (doc.file_hash) {
      card.dataset.fileHash = doc.file_hash;
    }

    const pages =
      doc.total_pages !== undefined
        ? doc.total_pages
        : doc.page_count !== undefined
          ? doc.page_count
          : '?';
    const chunks =
      doc.total_chunks !== undefined
        ? doc.total_chunks
        : doc.chunk_count !== undefined
          ? doc.chunk_count
          : 0;
    const vis = (doc.visibility || 'ORG').toUpperCase();
    const status = (doc.status || 'COMPLETED').toUpperCase();

    const activeJob = Object.values(state.uploadQueue).find(
      (j) => j.filename === doc.filename || (doc.file_hash && j.file_hash === doc.file_hash)
    );

    let statusBadgeHtml = '';
    if (status === 'PROCESSING' || (activeJob && activeJob.status === 'PROCESSING')) {
      const pCurr = (activeJob ? activeJob.processed_pages : doc.processed_pages) || 0;
      const pTot = (activeJob ? activeJob.total_pages : pages) || pages;
      statusBadgeHtml = `<span class="doc-status-badge doc-status-processing">Indexing · p.${escapeHtml(pCurr)}/${escapeHtml(pTot)}</span>`;
    } else if (status === 'PENDING' || (activeJob && activeJob.status === 'PENDING')) {
      const qPos = activeJob && activeJob.queue_position ? ` #${activeJob.queue_position}` : '';
      statusBadgeHtml = `<span class="doc-status-badge doc-status-queued">Queued${escapeHtml(qPos)}</span>`;
    }

    const mainRow = document.createElement('div');
    mainRow.className = 'doc-card-main';

    if (doc.file_hash) {
      const cbWrap = document.createElement('span');
      cbWrap.className = 'motion-checkbox';

      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.className = 'doc-select-checkbox';
      checkbox.checked = isSelected;
      checkbox.title = `Scope search to ${doc.filename}`;
      checkbox.setAttribute('aria-label', `Select ${doc.filename} for search`);
      checkbox.addEventListener('change', (e) => {
        e.stopPropagation();
        animateCheckboxElement(checkbox);
        toggleDocumentScope(doc.file_hash, checkbox.checked);
      });

      const cbBox = document.createElement('span');
      cbBox.className = 'motion-checkbox-box';
      cbBox.setAttribute('aria-hidden', 'true');
      cbBox.innerHTML =
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round">' +
        '<path class="motion-check-ghost" d="M4.5 12.6L9.5 17.5L19.5 6.8"></path>' +
        '<path class="motion-check-path" d="M4.5 12.6L9.5 17.5L19.5 6.8" pathLength="1"></path></svg>';

      cbWrap.appendChild(checkbox);
      cbWrap.appendChild(cbBox);
      mainRow.appendChild(cbWrap);

      mainRow.addEventListener('click', (e) => {
        if (e.target !== checkbox) {
          toggleDocumentScope(doc.file_hash);
        }
      });
    }

    const typeInfo = getDocTypeInfo(doc.filename);
    const typeBadge = document.createElement('span');
    typeBadge.className = `doc-type-icon ${typeInfo.cls}`;
    typeBadge.title = `${typeInfo.label} file`;
    typeBadge.innerHTML = typeInfo.svg;
    mainRow.appendChild(typeBadge);

    const infoDiv = document.createElement('div');
    infoDiv.className = 'doc-info';
    infoDiv.innerHTML = `
      <span class="doc-filename" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</span>
      <div class="doc-meta">
        <span>${escapeHtml(pages)}p · ${escapeHtml(chunks)}c</span>
        <span class="doc-meta-chip">${escapeHtml(vis)}</span>
        ${statusBadgeHtml}
      </div>
    `;
    mainRow.appendChild(infoDiv);
    card.appendChild(mainRow);

    const canDeleteCard =
      allowDelete &&
      doc.file_hash &&
      (staticMode ? doc.browser_uploaded === true : !authEnforced || isAdminRole);
    if (canDeleteCard) {
      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'doc-delete-btn';
      delBtn.title = 'Delete document';
      delBtn.setAttribute('aria-label', `Delete ${doc.filename}`);
      delBtn.innerHTML = SVG_ICONS.trash;
      delBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        deleteDocument(doc.file_hash);
      });
      card.appendChild(delBtn);
    }

    docList.appendChild(card);
  });

  updateDocumentScopeUI();
}

async function loadDocumentCatalog() {
  const docList = document.getElementById('doc-list');
  const countEl = document.getElementById('accessible-docs-count');
  if (!docList) return;

  if (state.capabilities && state.capabilities.mode === 'static_showcase') {
    const bundle = await getShowcaseBundle();
    const permittedDocs = bundle.documents.filter((d) => isDocPermittedForUser(d, state.currentUser));
    renderDocumentCards(permittedDocs, true);
    return;
  }

  try {
    const res = await fetch('/api/documents', {
      headers: getAuthHeaders(),
    });
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (res.status === 404 || (!res.ok && !contentType.includes('application/json'))) {
      const bundle = await getShowcaseBundle();
      if (bundle.documents.length > 0) {
        const permittedDocs = bundle.documents.filter((d) => isDocPermittedForUser(d, state.currentUser));
        renderDocumentCards(permittedDocs, true);
        return;
      }
    }
    if (!res.ok) {
      if (countEl) countEl.textContent = '0';
      docList.innerHTML = '<p class="text-dim text-sm">Unable to load document catalog.</p>';
      return;
    }

    const data = await safeParseJson(res);
    const docs = Array.isArray(data.documents) ? data.documents : [];
    renderDocumentCards(docs, Boolean(!state.capabilities || state.capabilities.upload_enabled !== false));
  } catch (err) {
    console.error('Document catalog load error:', err);
    const bundle = await getShowcaseBundle();
    if (bundle.documents.length > 0) {
      const permittedDocs = bundle.documents.filter((d) => isDocPermittedForUser(d, state.currentUser));
      renderDocumentCards(permittedDocs, true);
      return;
    }
    docList.innerHTML = '<p class="text-dim text-sm">Catalog connection error.</p>';
  }
}

// ---------------------------------------------------------------------------
// 6. RETRIEVAL MODE SELECTOR, ABSTENTION BANNERS & TELEMETRY RIBBON
// ---------------------------------------------------------------------------
function formatInlineMarkdown(escapedLine) {
  return escapedLine
    .replace(/`([^`]+)`/g, '<code class="md-code">$1</code>')
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/(^|[^*])\*([^*]+)\*(?!\*)/g, '$1<em>$2</em>');
}

function formatMarkdownToHtml(text) {
  const safeText = escapeHtml(text || '');
  const blocks = safeText.split(/\n\n+/);
  return blocks
    .map((block) => {
      const lines = block.split('\n');
      const isQuoteBlock = lines.every((l) => /^&gt;\s?/.test(l.trim()));
      if (isQuoteBlock) {
        const inner = lines
          .map((l) => formatInlineMarkdown(l.trim().replace(/^&gt;\s?/, '')))
          .join('<br/>');
        return `<blockquote class="md-quote">${inner}</blockquote>`;
      }

      const isListBlock = lines.every((l) => /^-\s+/.test(l.trim()));
      if (isListBlock) {
        const items = lines
          .map((l) => `<li>${formatInlineMarkdown(l.trim().replace(/^-\s+/, ''))}</li>`)
          .join('');
        return `<ul class="md-list">${items}</ul>`;
      }

      // Mixed block containing lines that may be quotes, bullets, or regular text
      const renderedLines = [];
      let listItems = [];
      const flushList = () => {
        if (listItems.length > 0) {
          renderedLines.push(`<ul class="md-list">${listItems.join('')}</ul>`);
          listItems = [];
        }
      };

      lines.forEach((line) => {
        const trimmed = line.trim();
        if (/^-\s+/.test(trimmed)) {
          listItems.push(`<li>${formatInlineMarkdown(trimmed.replace(/^-\s+/, ''))}</li>`);
        } else if (/^&gt;\s?/.test(trimmed)) {
          flushList();
          renderedLines.push(
            `<blockquote class="md-quote">${formatInlineMarkdown(trimmed.replace(/^&gt;\s?/, ''))}</blockquote>`
          );
        } else {
          flushList();
          renderedLines.push(`<p>${formatInlineMarkdown(line)}</p>`);
        }
      });
      flushList();
      return renderedLines.join('');
    })
    .join('');
}

function appendUserMessage(text) {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return null;

  const emptyState = chatHistory.querySelector('.empty-state');
  if (emptyState) emptyState.remove();

  const msgDiv = document.createElement('div');
  msgDiv.className = 'msg msg-user';
  msgDiv.textContent = text;

  chatHistory.appendChild(msgDiv);
  chatHistory.scrollTop = chatHistory.scrollHeight;
  return msgDiv;
}

function appendTypingIndicator() {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return null;

  const emptyState = chatHistory.querySelector('.empty-state');
  if (emptyState) emptyState.remove();

  const indicator = document.createElement('div');
  indicator.className = 'msg msg-ai typing';
  indicator.innerHTML = '<span></span><span></span><span></span>';
  chatHistory.appendChild(indicator);
  chatHistory.scrollTop = chatHistory.scrollHeight;
  return indicator;
}

function buildCitationsElement(citationsArray) {
  if (!Array.isArray(citationsArray) || citationsArray.length === 0) return null;

  const container = document.createElement('div');
  container.className = 'citations';

  citationsArray.forEach((cit, idx) => {
    const chip = document.createElement('span');
    chip.className = 'citation-chip';

    const pageStart = cit.page !== undefined ? cit.page : '?';
    const pageEnd = cit.page_end !== undefined && cit.page_end !== pageStart ? `–${cit.page_end}` : '';
    const pageLabel = `p.${pageStart}${pageEnd}`;
    const parentId = cit.parent_id ? String(cit.parent_id).slice(0, 10) : 'root';
    const scoreVal = typeof cit.score === 'number' ? cit.score.toFixed(3) : cit.score || '0.000';
    const snippetText = cit.snippet || 'No verbatim snippet available.';
    const contextualHdr = cit.contextual_header ? String(cit.contextual_header).trim() : '';

    const headerHtml = contextualHdr
      ? `<div class="citation-contextual-header">${escapeHtml(contextualHdr)}</div>`
      : '';

    chip.innerHTML = `
      ${SVG_ICONS.file}
      <span>[${idx + 1}] ${escapeHtml(cit.pdf || 'Document')}</span>
      <span class="citation-page">${escapeHtml(pageLabel)}</span>
      <span class="citation-parent">#${escapeHtml(parentId)}</span>
      <span class="citation-score">${escapeHtml(scoreVal)}</span>
      <span class="citation-tooltip">
        ${headerHtml}
        <div class="citation-snippet-body">${escapeHtml(snippetText)}</div>
      </span>
    `;
    container.appendChild(chip);
  });

  return container;
}

function buildTelemetryRibbon(data) {
  const telemetry = data.telemetry || {};
  const isCached = data.cached === true || telemetry.cached === true;
  const totalMs = Number(telemetry.total_latency_ms || 0).toFixed(1);
  const embedMs = Number(telemetry.embed_latency_ms || 0).toFixed(1);
  const searchMs = Number(telemetry.search_latency_ms || 0).toFixed(1);
  const rerankMs = Number(telemetry.rerank_latency_ms || 0).toFixed(1);
  const llmMs = Number(telemetry.llm_latency_ms || 0).toFixed(1);

  const promptTokens = telemetry.prompt_tokens !== undefined ? telemetry.prompt_tokens : 0;
  const completionTokens = telemetry.completion_tokens !== undefined ? telemetry.completion_tokens : 0;
  const estCost = Number(telemetry.estimated_cost_usd || 0).toFixed(6);
  const modeUsed = data.mode || state.mode;

  const cachedBadgeHtml = isCached
    ? `<span class="telemetry-chip telemetry-chip-cached" title="Retrieved instantly from Semantic Query Cache (<10ms)">
      ${SVG_ICONS.lightning}
      Cached (&lt;10ms)
    </span>`
    : '';

  const ribbon = document.createElement('div');
  ribbon.className = 'telemetry-ribbon';
  ribbon.innerHTML = `
    ${cachedBadgeHtml}
    <span class="telemetry-chip telemetry-total" title="Total Execution Latency">
      ${SVG_ICONS.clock}
      Total: ${escapeHtml(totalMs)}ms
    </span>
    <span class="telemetry-chip telemetry-breakdown" title="Pipeline Stage Breakdown">
      Embed: ${escapeHtml(embedMs)}ms | Search: ${escapeHtml(searchMs)}ms | Rerank: ${escapeHtml(rerankMs)}ms | LLM: ${escapeHtml(llmMs)}ms
    </span>
    <span class="telemetry-chip">
      ${SVG_ICONS.cpu}
      ${escapeHtml(promptTokens)}p / ${escapeHtml(completionTokens)}c
    </span>
    <span class="telemetry-chip telemetry-chip-accent">
      ${SVG_ICONS.dollar}
      $${escapeHtml(estCost)}
    </span>
    <span class="telemetry-chip">
      ${SVG_ICONS.layers}
      ${escapeHtml(modeUsed)}
    </span>
  `;
  return ribbon;
}

function getStepIconSvg(stepType) {
  const normalized = (stepType || '').toLowerCase();
  if (normalized === 'multi_query') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>';
  }
  if (normalized === 'retrieval') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"></polygon><polyline points="2 17 12 22 22 17"></polyline><polyline points="2 12 12 17 22 12"></polyline></svg>';
  }
  if (normalized === 'crag') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>';
  }
  if (normalized === 'tool') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"></polyline><line x1="12" y1="19" x2="20" y2="19"></line></svg>';
  }
  if (normalized === 'synthesis') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"></rect><rect x="9" y="9" width="6" height="6"></rect><line x1="9" y1="1" x2="9" y2="4"></line><line x1="15" y1="1" x2="15" y2="4"></line><line x1="9" y1="20" x2="9" y2="23"></line><line x1="15" y1="20" x2="15" y2="23"></line><line x1="20" y1="9" x2="23" y2="9"></line><line x1="20" y1="14" x2="23" y2="14"></line><line x1="1" y1="9" x2="4" y2="9"></line><line x1="1" y1="14" x2="4" y2="14"></line></svg>';
  }
  if (normalized === 'memory' || normalized === 'memory_persist') {
    return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><polyline points="12 6 12 12 16 14"></polyline></svg>';
  }
  return '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>';
}

function buildReasoningTraceAccordion(reasoningTrace, toolCalls, statusLabel = 'CRAG Grounded') {
  const steps = Array.isArray(reasoningTrace) ? reasoningTrace : [];
  const tools = Array.isArray(toolCalls) ? toolCalls : [];
  if (steps.length === 0 && tools.length === 0) return null;

  const container = document.createElement('div');
  container.className = 'reasoning-accordion';

  const totalSteps = steps.length;
  const toggleBtn = document.createElement('button');
  toggleBtn.type = 'button';
  toggleBtn.className = 'reasoning-toggle-btn';
  toggleBtn.setAttribute('aria-expanded', 'false');
  toggleBtn.innerHTML = `
    <div class="reasoning-toggle-left">
      <svg class="reasoning-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <circle cx="12" cy="12" r="10"></circle>
        <polyline points="12 6 12 12 16 14"></polyline>
      </svg>
      <span>Agent Reasoning Trace</span>
      <span class="reasoning-count-badge">${totalSteps} step${totalSteps === 1 ? '' : 's'}</span>
    </div>
    <div class="reasoning-toggle-right">
      <span class="reasoning-status-pill">${escapeHtml(statusLabel)}</span>
      <svg class="reasoning-chevron" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="6 9 12 15 18 9"></polyline>
      </svg>
    </div>
  `;

  const contentBox = document.createElement('div');
  contentBox.className = 'reasoning-content hidden';

  const timeline = document.createElement('div');
  timeline.className = 'reasoning-timeline';

  steps.forEach((stepItem) => {
    const itemEl = document.createElement('div');
    itemEl.className = 'reasoning-step-item';
    const iconSvg = getStepIconSvg(stepItem.step);

    itemEl.innerHTML = `
      <div class="step-indicator">
        ${iconSvg}
      </div>
      <div class="step-details">
        <span class="step-title">${escapeHtml(stepItem.title || stepItem.step || 'Step')}</span>
        <span class="step-desc">${escapeHtml(stepItem.detail || '')}</span>
      </div>
    `;
    timeline.appendChild(itemEl);
  });

  if (tools.length > 0) {
    const toolRow = document.createElement('div');
    toolRow.className = 'reasoning-tool-row';
    tools.forEach((tc) => {
      const chip = document.createElement('span');
      chip.className = 'tool-call-chip';
      const toolName = tc.tool || 'tool';
      const toolStatus = tc.status || 'executed';
      chip.innerHTML = `
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <polyline points="4 17 10 11 4 5"></polyline>
          <line x1="12" y1="19" x2="20" y2="19"></line>
        </svg>
        <strong>${escapeHtml(toolName)}</strong>: ${escapeHtml(toolStatus)}
      `;
      toolRow.appendChild(chip);
    });
    timeline.appendChild(toolRow);
  }

  contentBox.appendChild(timeline);
  container.appendChild(toggleBtn);
  container.appendChild(contentBox);

  toggleBtn.addEventListener('click', () => {
    const isExpanded = toggleBtn.classList.toggle('expanded');
    contentBox.classList.toggle('hidden', !isExpanded);
    toggleBtn.setAttribute('aria-expanded', isExpanded ? 'true' : 'false');
  });

  return container;
}

function getReasoningStatusLabel(data) {
  if (!data) return 'CRAG Grounded';
  if (data.mode === 'bm25_showcase') {
    if (data.abstained) return 'Showcase Gate';
    return data.provider_status === 'live' ? 'Gemini 3.5 Reasoned' : 'Showcase Extractive';
  }
  return 'CRAG Grounded';
}

function createProviderFallbackBadge(data) {
  const isExtractive = data.provider_status === 'degraded_extractive';
  const badge = document.createElement('div');
  badge.className = 'provider-notice-badge';
  const suffix = data.fallback_reason ? ` · ${data.fallback_reason}` : '';
  const label = isExtractive
    ? `Extractive Grounded Synthesis (Primary LLM Unavailable${suffix})`
    : 'Automatic Failover Active (Cloud Gemini Backup)';
  badge.innerHTML = `
    ${SVG_ICONS.alert}
    <span>${escapeHtml(label)}</span>
  `;
  return badge;
}

function renderQueryResponse(data) {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return;

  if (data.abstained === true) {
    const reason = (data.abstention_reason || 'LOW_CONFIDENCE').toUpperCase();
    let bannerClass = 'abstention-low-confidence';
    let iconSvg = SVG_ICONS.alert;

    if (reason === 'RBAC_EMPTY_RETRIEVAL' || reason === 'EMPTY_RETRIEVAL') {
      bannerClass = 'abstention-rbac-empty';
      iconSvg = SVG_ICONS.shield;
    } else if (reason === 'LLM_ABSTAIN') {
      bannerClass = 'abstention-llm-abstain';
      iconSvg = SVG_ICONS.alert;
    }

    const topScoreText =
      data.top_score !== null && data.top_score !== undefined
        ? Number(data.top_score).toFixed(3)
        : 'N/A';

    const banner = document.createElement('div');
    banner.className = `abstention-banner ${bannerClass}`;
    banner.innerHTML = `
      ${iconSvg}
      <div class="abstention-content">
        <div><strong>Two-Tier Abstention Gate [${escapeHtml(reason)}]</strong> (Top Rerank Score: <code>${escapeHtml(topScoreText)}</code>)</div>
        <div style="margin-top: 4px;">${escapeHtml(data.answer || 'I cannot answer this based on the provided documents.')}</div>
      </div>
    `;
    const contentBox = banner.querySelector('.abstention-content');
    if (contentBox) {
      const reasoningAccordion = buildReasoningTraceAccordion(data.reasoning_trace, data.tool_calls, getReasoningStatusLabel(data));
      if (reasoningAccordion) {
        contentBox.appendChild(reasoningAccordion);
      }
      contentBox.appendChild(buildTelemetryRibbon(data));
    }
    chatHistory.appendChild(banner);
  } else {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'msg msg-ai';

    if (data.provider_fallback === true || data.provider_status === 'degraded_extractive') {
      msgDiv.appendChild(createProviderFallbackBadge(data));
    }

    const contentWrapper = document.createElement('div');
    contentWrapper.innerHTML = formatMarkdownToHtml(data.answer || '');
    msgDiv.appendChild(contentWrapper);

    const citationsEl = buildCitationsElement(data.citations);
    if (citationsEl) {
      msgDiv.appendChild(citationsEl);
    }

    const reasoningAccordion = buildReasoningTraceAccordion(data.reasoning_trace, data.tool_calls, getReasoningStatusLabel(data));
    if (reasoningAccordion) {
      msgDiv.appendChild(reasoningAccordion);
    }

    msgDiv.appendChild(buildTelemetryRibbon(data));
    chatHistory.appendChild(msgDiv);
  }

  chatHistory.scrollTop = chatHistory.scrollHeight;

  if (typeof ChatSessionController !== 'undefined' && ChatSessionController.onQueryCompleted) {
    ChatSessionController.onQueryCompleted(data);
  }
}

function createQueryErrorCard(message, queryBody) {
  const errCard = document.createElement('div');
  errCard.className = 'query-error-card';
  const msgSpan = document.createElement('span');
  msgSpan.textContent = message;
  errCard.appendChild(msgSpan);

  if (queryBody && queryBody.query) {
    const retryBtn = document.createElement('button');
    retryBtn.type = 'button';
    retryBtn.className = 'retry-query-btn';
    retryBtn.textContent = 'Retry';
    retryBtn.addEventListener('click', () => {
      errCard.closest('.msg-ai')?.remove();
      submitGroundedQuery(queryBody.query, { skipUserEcho: true });
    });
    errCard.appendChild(retryBtn);
  }
  return errCard;
}

const SHOWCASE_STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'was', 'were', 'with', 'that', 'this', 'from',
  'what', 'when', 'where', 'which', 'who', 'how', 'why', 'does', 'did', 'can',
  'could', 'would', 'should', 'about', 'into', 'onto', 'upon', 'your', 'has',
  'have', 'had', 'not', 'is', 'of', 'in', 'to', 'on', 'at', 'by', 'as', 'it',
  'or', 'an', 'be', 'do', 'if', 'so', 'no', 'my', 'we', 'he', 'she', 'they',
  'its', 'their', 'there', 'these', 'those', 'them', 'been', 'being', 'more',
  'most', 'some', 'such', 'also', 'only', 'than', 'then', 'very', 'well',
  'will', 'just', 'like', 'help', 'prevent', 'explain', 'summarize', 'summary',
  'overview', 'describe', 'tell', 'give', 'list', 'compare', 'difference',
  'between', 'main', 'key', 'please', 'show', 'find', 'using', 'used',
  'make', 'makes', 'across', 'within', 'through',
]);

function tokenizeShowcaseText(raw) {
  const baseTokens = String(raw || '')
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  const expanded = [];
  for (const tok of baseTokens) {
    expanded.push(tok);
    if (tok.includes('-')) {
      for (const part of tok.split('-')) {
        if (part && part.length >= 3) expanded.push(part);
      }
    }
  }
  return expanded;
}

function collectShowcaseConversationHistory(maxTurns = 3) {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return '';
  const items = Array.from(chatHistory.querySelectorAll('.msg-user, .msg-ai'));
  const lines = [];
  for (const el of items.slice(-maxTurns * 2)) {
    if (el.querySelector('.query-error-card')) continue;
    if (el.classList.contains('msg-user')) {
      const txt = (el.textContent || '').trim();
      if (txt) lines.push(`User: ${txt.slice(0, 300)}`);
    } else if (el.classList.contains('msg-ai')) {
      const clone = el.cloneNode(true);
      clone
        .querySelectorAll('.citations, .reasoning-accordion, .telemetry-ribbon, .provider-notice-badge')
        .forEach((n) => n.remove());
      const txt = (clone.textContent || '').trim();
      if (txt) lines.push(`Assistant: ${txt.slice(0, 500)}`);
    }
  }
  return lines.join('\n');
}

function collectBroadShowcaseParents(candidateChunks, maxBlocks = 8) {
  const byParent = new Map();
  for (const c of candidateChunks) {
    const pid = c.parent_id || `${c.pdf}::${c.page}`;
    if (!byParent.has(pid)) byParent.set(pid, c);
  }
  const unique = Array.from(byParent.values());
  if (unique.length <= maxBlocks) return unique;
  const picked = [];
  const step = unique.length / maxBlocks;
  for (let i = 0; i < maxBlocks; i += 1) {
    picked.push(unique[Math.floor(i * step)]);
  }
  return picked;
}

async function runStaticShowcaseQuery(queryBody, signal) {
  const t0 = performance.now();
  const bundle = await getShowcaseBundle();
  const activeUser = state.currentUser || resolveDemoPersonaUser('admin_default');
  const accessibleDocs = bundle.documents.filter((d) => isDocPermittedForUser(d, activeUser));
  const requestedHashes = Array.isArray(queryBody.file_hashes)
    ? new Set(queryBody.file_hashes.filter((h) => typeof h === 'string' && h.trim()))
    : null;
  const scopedDocs =
    requestedHashes && requestedHashes.size > 0
      ? accessibleDocs.filter((d) => d.file_hash && requestedHashes.has(d.file_hash))
      : accessibleDocs;

  if (scopedDocs.length === 0) {
    const noAccessible = accessibleDocs.length === 0;
    const out = {
      answer: noAccessible
        ? `I cannot answer this based on accessible documents for tenant '${activeUser.org_id}'.`
        : 'No selected documents are accessible for this query scope.',
      citations: [],
      abstained: true,
      abstention_reason: noAccessible ? 'RBAC_EMPTY_RETRIEVAL' : 'EMPTY_RETRIEVAL',
      top_score: 0.0,
      mode: 'bm25_showcase',
      telemetry: {
        total_latency_ms: performance.now() - t0,
        search_latency_ms: performance.now() - t0,
        embed_latency_ms: 0,
        rerank_latency_ms: 0,
        llm_latency_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        estimated_cost_usd: 0,
      },
      reasoning_trace: [
        {
          step: 'retrieval',
          title: noAccessible ? 'RBAC Tenant Filter' : 'Document Scope Filter',
          detail: noAccessible
            ? `0 documents accessible for ${activeUser.org_id}.`
            : '0 selected documents matched current scope.',
        },
      ],
    };
    renderQueryResponse(out);
    return out;
  }

  const geminiKey = (
    queryBody.api_key ||
    state.geminiApiKey ||
    (document.getElementById('gemini-api-key') && document.getElementById('gemini-api-key').value) ||
    ''
  ).trim();
  const hasGeminiKey = Boolean(geminiKey && state.provider === 'gemini');

  const permittedFiles = new Set(scopedDocs.map((d) => d.filename));
  const candidateChunks = bundle.chunks.filter((c) => {
    if (requestedHashes && requestedHashes.size > 0) {
      return c.file_hash ? requestedHashes.has(c.file_hash) : permittedFiles.has(c.pdf);
    }
    return permittedFiles.has(c.pdf);
  });

  const rawTerms = tokenizeShowcaseText(queryBody.query).filter(
    (w) => !SHOWCASE_STOPWORDS.has(w) && (w.length >= 3 || /\d/.test(w))
  );
  const terms = Array.from(new Set(rawTerms));

  const totalChunks = Math.max(candidateChunks.length, 1);
  const termDf = {};
  const chunkHayTokensList = candidateChunks.map((chunk) => {
    const childHay = `${chunk.contextual_header || ''} ${chunk.text || ''}`.toLowerCase();
    const parentHay = `${chunk.parent_text || ''}`.toLowerCase();
    const combinedHay = `${childHay} ${parentHay}`;
    const combinedSet = new Set(tokenizeShowcaseText(combinedHay));
    for (const term of terms) {
      if (combinedSet.has(term) || (term.length >= 5 && combinedHay.includes(term))) {
        termDf[term] = (termDf[term] || 0) + 1;
      }
    }
    return { chunk, childHay, parentHay, combinedSet, combinedHay };
  });

  const maxPossibleWeight = terms.reduce((acc, term) => {
    const df = termDf[term] || 0;
    const idf = Math.log((totalChunks + 1) / (df + 0.5)) + 0.5;
    return acc + idf * (term.length >= 5 ? 1.25 : 1.0);
  }, 0);

  const scored = [];
  if (terms.length > 0) {
    for (const item of chunkHayTokensList) {
      let matchedWeight = 0;
      let matchedCount = 0;
      let childHits = 0;
      for (const term of terms) {
        const df = termDf[term] || 0;
        const idf = Math.log((totalChunks + 1) / (df + 0.5)) + 0.5;
        const termScale = idf * (term.length >= 5 ? 1.25 : 1.0);
        const inChild = item.childHay.includes(term) && (item.combinedSet.has(term) || term.length >= 5);
        const inParent = item.parentHay.includes(term) && (item.combinedSet.has(term) || term.length >= 5);
        if (inChild || inParent) {
          matchedCount += 1;
          matchedWeight += inChild ? termScale : termScale * 0.7;
          if (inChild) childHits += 1;
        }
      }
      if (matchedCount > 0) {
        const denom = Math.max(maxPossibleWeight * 0.85, 1);
        const normScore = Math.min(0.98, (matchedWeight / denom) + (childHits > 0 ? 0.05 : 0));
        scored.push({ chunk: item.chunk, score: normScore, matchedCount });
      }
    }
    scored.sort((a, b) => b.score - a.score);
  }

  const parentDedupHits = [];
  const seenParents = new Set();
  for (const item of scored) {
    const pid = item.chunk.parent_id || `${item.chunk.pdf}::${item.chunk.page}`;
    if (seenParents.has(pid)) continue;
    seenParents.add(pid);
    parentDedupHits.push(item);
  }

  const maxHits = hasGeminiKey ? 8 : 4;
  let topHits = parentDedupHits.slice(0, maxHits);
  let topScore = topHits.length > 0 ? topHits[0].score : 0.0;
  const searchMs = performance.now() - t0;

  const isBroadSummaryIntent = /\b(summarize|summary|overview|key points|main points|highlights|compare|analyze|explain the document|all requirements)\b/i.test(
    queryBody.query
  );
  const conversationHistory = hasGeminiKey ? collectShowcaseConversationHistory(3) : '';
  const isFollowUpQuery = Boolean(hasGeminiKey && conversationHistory && terms.length <= 2);

  if (hasGeminiKey && (isBroadSummaryIntent || isFollowUpQuery) && candidateChunks.length > 0) {
    const broadChunks = collectBroadShowcaseParents(candidateChunks, maxHits);
    for (const bc of broadChunks) {
      const pid = bc.parent_id || `${bc.pdf}::${bc.page}`;
      if (!seenParents.has(pid) && topHits.length < maxHits) {
        seenParents.add(pid);
        topHits.push({ chunk: bc, score: Math.max(topScore, 0.55), matchedCount: 1 });
      }
    }
    if (topHits.length > 0 && topScore === 0.0) {
      topScore = 0.55;
    }
  }

  const shouldAbstain = hasGeminiKey
    ? topHits.length === 0
    : topHits.length === 0 || topScore < 0.25;

  if (shouldAbstain) {
    const out = {
      answer: 'I cannot answer this based on the provided documents. No matching showcase excerpts met threshold.',
      citations: [],
      abstained: true,
      abstention_reason: 'LOW_CONFIDENCE',
      top_score: Number(topScore.toFixed(3)),
      mode: 'bm25_showcase',
      telemetry: {
        total_latency_ms: performance.now() - t0,
        search_latency_ms: searchMs,
        embed_latency_ms: 0,
        rerank_latency_ms: 0,
        llm_latency_ms: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        estimated_cost_usd: 0,
      },
      reasoning_trace: [
        { step: 'crag', title: 'Showcase Retrieval Abstention Gate', detail: `Top score ${topScore.toFixed(3)} matched 0 domain blocks.` },
      ],
    };
    renderQueryResponse(out);
    return out;
  }

  const citations = topHits.map(({ chunk, score }) => ({
    pdf: chunk.pdf,
    page: chunk.page,
    page_end: chunk.page_end,
    parent_id: chunk.parent_id,
    score: Number(score.toFixed(3)),
    snippet: String(chunk.text || '').slice(0, 240),
    contextual_header: chunk.contextual_header || `[Document: ${chunk.pdf} | Page: ${chunk.page}]`,
  }));

  const contextBlocks = topHits.map(
    ({ chunk }) => `--- ${chunk.contextual_header || chunk.pdf} ---\n${chunk.parent_text || chunk.text}`
  );
  const extractiveLines = topHits.slice(0, 3).map(
    ({ chunk }) => `**From ${chunk.pdf} (p.${chunk.page}):**\n> ${String(chunk.text || '').slice(0, 320)}`
  );
  let answer = extractiveLines.join('\n\n');
  let providerStatus = 'live';
  let providerFallback = false;
  let fallbackReason = '';
  let llmMs = 0;

  if (hasGeminiKey) {
    const tLlm = performance.now();
    try {
      const historyBlock = conversationHistory
        ? `\n\n--- Prior Conversation Turns ---\n${conversationHistory}`
        : '';
      const prompt =
        'You are Prism-RAG, an enterprise analytical AI assistant. ' +
        'Reason step-by-step across ALL provided document excerpts to synthesize a clear, accurate, well-structured answer. ' +
        'Connect related facts, rules, thresholds, formulas, and mechanisms directly from the context, and cite sources inline like [filename, p.X]. ' +
        'Only if none of the provided excerpts contain facts relevant to the question, state cleanly: "I cannot answer this based on the provided documents."\n\n' +
        `--- Retrieved Document Contexts (${topHits.length} parent blocks across ${scopedDocs.length} doc(s)) ---\n` +
        contextBlocks.join('\n\n') +
        historyBlock +
        `\n\n--- Question ---\n${queryBody.query}\n\nGrounded Reasoned Answer:`;

      const gRes = await fetch(
        `https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash:generateContent?key=${encodeURIComponent(geminiKey)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            contents: [{ parts: [{ text: prompt }] }],
            generationConfig: { temperature: 0.2, maxOutputTokens: 4096 },
          }),
          signal,
        }
      );
      const gJson = await safeParseJson(gRes);
      if (!gRes.ok) {
        const errMsg =
          (gJson && gJson.error && gJson.error.message) || `Gemini HTTP ${gRes.status}`;
        const errStatus = (gJson && gJson.error && gJson.error.status) || '';
        const err = new Error(errMsg);
        err.httpStatus = gRes.status;
        err.apiStatus = errStatus;
        throw err;
      }

      const candidate = gJson && Array.isArray(gJson.candidates) ? gJson.candidates[0] : null;
      const parts = (candidate && candidate.content && candidate.content.parts) || [];
      let gemText = parts
        .filter((p) => p && typeof p.text === 'string' && !p.thought)
        .map((p) => p.text)
        .join('')
        .trim();
      if (!gemText) {
        gemText = parts
          .filter((p) => p && typeof p.text === 'string')
          .map((p) => p.text)
          .join('')
          .trim();
      }
      if (!gemText) {
        const reason = (candidate && candidate.finishReason) || 'EMPTY_RESPONSE';
        const emptyErr = new Error(`Gemini returned an empty response (${reason}).`);
        emptyErr.httpStatus = 502;
        throw emptyErr;
      }
      answer = gemText;
      llmMs = performance.now() - tLlm;

      if (answer.toLowerCase().includes('cannot answer this based on the provided documents')) {
        const abstOut = {
          answer,
          citations: [],
          abstained: true,
          abstention_reason: 'LLM_ABSTAIN',
          top_score: Number(topScore.toFixed(3)),
          mode: 'bm25_showcase',
          provider_status: 'live',
          provider_fallback: false,
          telemetry: {
            total_latency_ms: performance.now() - t0,
            search_latency_ms: searchMs,
            embed_latency_ms: 0,
            rerank_latency_ms: 0,
            llm_latency_ms: llmMs,
            prompt_tokens: Math.ceil(prompt.length / 4),
            completion_tokens: Math.ceil(answer.length / 4),
            estimated_cost_usd: 0,
          },
          reasoning_trace: [
            { step: 'retrieval', title: 'IDF & Parent-Context Retrieval', detail: `Inspected ${topHits.length} parent blocks across ${scopedDocs.length} doc(s).` },
            { step: 'synthesis', title: 'Gemini 3.5 Abstention Check', detail: 'Verified insufficient evidence in retrieved blocks.' },
          ],
        };
        renderQueryResponse(abstOut);
        return abstOut;
      }
    } catch (gemErr) {
      if (gemErr && gemErr.name === 'AbortError') throw gemErr;
      llmMs = performance.now() - tLlm;
      const msg = (gemErr && gemErr.message) || 'Unknown Gemini API error';
      const isQuotaLimit =
        gemErr &&
        (gemErr.httpStatus === 429 || /RESOURCE_EXHAUSTED|quota|rate.?limit/i.test(msg));
      if (!isQuotaLimit) {
        const statusPrefix = gemErr && gemErr.httpStatus ? `HTTP ${gemErr.httpStatus}: ` : '';
        throw new Error(`Gemini API request failed (${statusPrefix}${msg})`);
      }
      providerStatus = 'degraded_extractive';
      providerFallback = true;
      fallbackReason = 'API Quota Limit Reached (HTTP 429)';
    }
  } else {
    providerStatus = 'degraded_extractive';
    providerFallback = true;
    fallbackReason = 'No Gemini Key Active';
  }

  const totalMs = performance.now() - t0;
  const out = {
    answer,
    citations,
    abstained: false,
    abstention_reason: null,
    mode: 'bm25_showcase',
    top_score: Number(topScore.toFixed(3)),
    provider_status: providerStatus,
    provider_fallback: providerFallback,
    fallback_reason: fallbackReason,
    telemetry: {
      total_latency_ms: totalMs,
      search_latency_ms: searchMs,
      embed_latency_ms: 0,
      rerank_latency_ms: 0,
      llm_latency_ms: llmMs,
      prompt_tokens: Math.ceil(contextBlocks.join(' ').length / 4),
      completion_tokens: Math.ceil(answer.length / 4),
      estimated_cost_usd: 0,
    },
    reasoning_trace: [
      {
        step: 'retrieval',
        title: 'IDF & Parent-Context Retrieval',
        detail: `Retrieved ${topHits.length} unique parent blocks across ${scopedDocs.length} ${requestedHashes && requestedHashes.size > 0 ? 'selected' : 'indexed'} document(s).`,
      },
      ...(conversationHistory
        ? [{ step: 'memory', title: 'Conversation Context Attached', detail: 'Included recent turns for multi-turn continuity.' }]
        : []),
      {
        step: 'synthesis',
        title: providerStatus === 'live' ? 'Gemini 3.5 Flash Reasoning & Synthesis' : 'Extractive Fallback Synthesis',
        detail:
          providerStatus === 'live'
            ? `Synthesized grounded answer via Gemini 3.5 Flash in ${Math.round(llmMs)}ms.`
            : `Fallback reason: ${fallbackReason || 'LLM unavailable'}.`,
      },
    ],
  };
  renderQueryResponse(out);
  return out;
}

async function executeSyncQueryFallback(queryBody, signal) {
  const res = await fetch('/api/query', {
    method: 'POST',
    headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify(queryBody),
    signal,
  });

  if (isStrictAuthFailure(res)) {
    setConnectionStatus(false, 'Auth Error');
    const overlay = document.getElementById('login-gate-overlay');
    if (overlay) overlay.classList.remove('hidden');
    throw new Error('Authentication required (HTTP 401).');
  }

  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  if (res.status === 404 || (!res.ok && !contentType.includes('application/json'))) {
    // Edge proxy returned static 404 HTML/JSON for /api/query -> seamlessly serve static showcase index
    state.capabilities.mode = 'static_showcase';
    state.capabilities.stream_enabled = false;
    state.capabilities.upload_enabled = true;
    applyCapabilitiesUI();
    return runStaticShowcaseQuery(queryBody, signal);
  }

  if (!res.ok) {
    const errData = await safeParseJson(res);
    throw new Error(formatHttpError(res, errData, 'Query request failed'));
  }

  const data = await safeParseJson(res);
  renderQueryResponse(data);
  return data;
}

async function streamQueryResponse(queryBody, options = {}) {
  const chatHistory = document.getElementById('chat-history');
  if (!chatHistory) return null;

  abortActiveQuery();
  const controller = new AbortController();
  state.activeQueryAbortController = controller;

  const emptyState = chatHistory.querySelector('.empty-state');
  if (emptyState) emptyState.remove();

  if (state.capabilities && state.capabilities.mode === 'static_showcase') {
    try {
      return await runStaticShowcaseQuery(queryBody, controller.signal);
    } catch (err) {
      if (err && err.name === 'AbortError') return null;
      const msgDiv = document.createElement('div');
      msgDiv.className = 'msg msg-ai';
      msgDiv.appendChild(createQueryErrorCard(err.message || 'Showcase query failed.', queryBody));
      chatHistory.appendChild(msgDiv);
      chatHistory.scrollTop = chatHistory.scrollHeight;
      throw err;
    } finally {
      if (state.activeQueryAbortController === controller) {
        state.activeQueryAbortController = null;
      }
    }
  }

  if (state.capabilities && state.capabilities.stream_enabled === false) {
    try {
      return await executeSyncQueryFallback(queryBody, controller.signal);
    } finally {
      if (state.activeQueryAbortController === controller) {
        state.activeQueryAbortController = null;
      }
    }
  }

  // Create active AI message container
  const msgDiv = document.createElement('div');
  msgDiv.className = 'msg msg-ai streaming-active';

  const contentWrapper = document.createElement('div');
  contentWrapper.className = 'msg-content-wrapper';

  const cursorSpan = document.createElement('span');
  cursorSpan.className = 'streaming-cursor';

  msgDiv.appendChild(contentWrapper);
  msgDiv.appendChild(cursorSpan);
  chatHistory.appendChild(msgDiv);
  chatHistory.scrollTop = chatHistory.scrollHeight;

  let accumulatedText = '';
  let finalData = null;

  try {
    let res = await fetch('/api/query/stream', {
      method: 'POST',
      headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(queryBody),
      signal: controller.signal,
    });

    // Strict 401 gate (only when auth_enabled === true)
    if (isStrictAuthFailure(res)) {
      msgDiv.remove();
      setConnectionStatus(false, 'Auth Error');
      const overlay = document.getElementById('login-gate-overlay');
      if (overlay) overlay.classList.remove('hidden');
      throw new Error('Authentication required (HTTP 401).');
    }

    // Disambiguate session 404 vs missing /api/query/stream endpoint 404/405/501
    if (res.status === 404) {
      const errData404 = await safeParseJson(res);
      const detailStr = typeof errData404.detail === 'string' ? errData404.detail.toLowerCase() : '';
      if (
        detailStr.includes('session') &&
        typeof ChatSessionController !== 'undefined' &&
        ChatSessionController.activeSessionId
      ) {
        ChatSessionController.activeSessionId = null;
        safeStorageRemove('rag_active_session_id');
        await ChatSessionController.createNewSession();
        if (ChatSessionController.activeSessionId) {
          queryBody.session_id = ChatSessionController.activeSessionId;
          res = await fetch('/api/query/stream', {
            method: 'POST',
            headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
            body: JSON.stringify(queryBody),
            signal: controller.signal,
          });
        } else {
          delete queryBody.session_id;
          msgDiv.remove();
          return await executeSyncQueryFallback(queryBody, controller.signal);
        }
      } else {
        msgDiv.remove();
        return await executeSyncQueryFallback(queryBody, controller.signal);
      }
    }

    if (res.status === 405 || res.status === 501) {
      msgDiv.remove();
      return await executeSyncQueryFallback(queryBody, controller.signal);
    }

    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (res.ok && contentType.includes('application/json') && !contentType.includes('text/event-stream')) {
      const jsonData = await safeParseJson(res);
      msgDiv.remove();
      renderQueryResponse(jsonData);
      return jsonData;
    }

    if (!res.ok) {
      const errData = await safeParseJson(res);
      if (res.status === 404) {
        msgDiv.remove();
        return await executeSyncQueryFallback(queryBody, controller.signal);
      }
      throw new Error(formatHttpError(res, errData, 'Streaming query request failed'));
    }

    if (!res.body) {
      msgDiv.remove();
      return await executeSyncQueryFallback(queryBody, controller.signal);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split('\n\n');
      buffer = parts.pop() || '';

      for (const part of parts) {
        const trimmed = part.trim();
        if (!trimmed.startsWith('data: ')) continue;
        const jsonStr = trimmed.slice(6);
        let event = null;
        try {
          event = JSON.parse(jsonStr);
        } catch (_) {
          continue;
        }

        if (event.error) {
          throw new Error(event.error);
        }

        if (event.token) {
          accumulatedText += event.token;
          contentWrapper.innerHTML = formatMarkdownToHtml(accumulatedText);
          chatHistory.scrollTop = chatHistory.scrollHeight;
        }

        if (event.done) {
          finalData = event;
        }
      }
    }

    if (buffer.trim()) {
      const trimmed = buffer.trim();
      if (trimmed.startsWith('data: ')) {
        try {
          const event = JSON.parse(trimmed.slice(6));
          if (event.error) throw new Error(event.error);
          if (event.done) finalData = event;
          else if (event.token) {
            accumulatedText += event.token;
            contentWrapper.innerHTML = formatMarkdownToHtml(accumulatedText);
          }
        } catch (tailErr) {
          if (tailErr && !String(tailErr.message || '').includes('JSON')) throw tailErr;
        }
      }
    }

    cursorSpan.remove();
    msgDiv.classList.remove('streaming-active');

    if (finalData) {
      if (finalData.abstained === true) {
        msgDiv.remove();
        renderQueryResponse(finalData);
        return finalData;
      }

      const answerText = finalData.answer || accumulatedText;
      contentWrapper.innerHTML = formatMarkdownToHtml(answerText);

      if (finalData.provider_fallback === true || finalData.provider_status === 'degraded_extractive') {
        msgDiv.insertBefore(createProviderFallbackBadge(finalData), contentWrapper);
      }

      if (Array.isArray(finalData.citations) && finalData.citations.length > 0) {
        const citationsEl = buildCitationsElement(finalData.citations);
        if (citationsEl) msgDiv.appendChild(citationsEl);
      }

      const reasoningAccordion = buildReasoningTraceAccordion(finalData.reasoning_trace, finalData.tool_calls, getReasoningStatusLabel(finalData));
      if (reasoningAccordion) {
        msgDiv.appendChild(reasoningAccordion);
      }

      msgDiv.appendChild(buildTelemetryRibbon(finalData));

      if (typeof ChatSessionController !== 'undefined' && ChatSessionController.onQueryCompleted) {
        ChatSessionController.onQueryCompleted(finalData);
      }

      chatHistory.scrollTop = chatHistory.scrollHeight;
      return finalData;
    } else if (accumulatedText.trim()) {
      contentWrapper.innerHTML = formatMarkdownToHtml(accumulatedText);
      const partialBanner = document.createElement('div');
      partialBanner.className = 'partial-stream-banner';
      partialBanner.innerHTML = '<span>Stream interrupted before completion telemetry arrived.</span>';
      const retryBtn = document.createElement('button');
      retryBtn.type = 'button';
      retryBtn.className = 'retry-query-btn';
      retryBtn.textContent = 'Retry';
      retryBtn.addEventListener('click', () => {
        msgDiv.remove();
        submitGroundedQuery(queryBody.query, { skipUserEcho: true });
      });
      partialBanner.appendChild(retryBtn);
      msgDiv.appendChild(partialBanner);
      chatHistory.scrollTop = chatHistory.scrollHeight;
      return { answer: accumulatedText, partial: true };
    } else {
      msgDiv.remove();
      return await executeSyncQueryFallback(queryBody, controller.signal);
    }
  } catch (err) {
    cursorSpan.remove();
    msgDiv.classList.remove('streaming-active');
    if (err && err.name === 'AbortError') {
      if (!accumulatedText.trim()) {
        msgDiv.remove();
      } else {
        const cancelNote = document.createElement('div');
        cancelNote.className = 'partial-stream-banner';
        cancelNote.textContent = 'Generation stopped (cancelled by newer action).';
        msgDiv.appendChild(cancelNote);
      }
      return null;
    }
    console.error('SSE streaming error:', err);
    contentWrapper.innerHTML = '';
    contentWrapper.appendChild(
      createQueryErrorCard(err.message || 'Streaming request failed.', queryBody)
    );
    chatHistory.scrollTop = chatHistory.scrollHeight;
    throw err;
  } finally {
    if (state.activeQueryAbortController === controller) {
      state.activeQueryAbortController = null;
    }
  }
}

const ChatSessionController = {
  activeSessionId: safeStorageGet('rag_active_session_id', null),
  sessionTitle: 'Investigation Session',
  turnCount: 0,
  sessions: [],

  canUseSessions() {
    if (!state.capabilities || state.capabilities.sessions_enabled === false) return false;
    if (state.capabilities.auth_enabled && !state.token) return false;
    return true;
  },

  init() {
    this.wireListeners();
    this.updateHeaderUI();
    this.renderSessionsList();
  },

  wireListeners() {
    const newSessionNavBtn = document.getElementById('new-session-btn');
    const workspaceNewSessionBtn = document.getElementById('workspace-new-session-btn');
    const clearChatBtn = document.getElementById('clear-chat-btn');

    if (newSessionNavBtn) {
      newSessionNavBtn.addEventListener('click', () => {
        abortActiveQuery();
        this.createNewSession();
      });
    }

    if (workspaceNewSessionBtn) {
      workspaceNewSessionBtn.addEventListener('click', () => {
        abortActiveQuery();
        this.createNewSession();
      });
    }

    if (clearChatBtn) {
      clearChatBtn.addEventListener('click', () => {
        abortActiveQuery();
        this.resetChatHistoryUI();
        this.turnCount = 0;
        this.updateHeaderUI();
      });
    }
  },

  updateHeaderUI() {
    const activeIndicator = document.getElementById('active-session-title');
    const displayTitle = document.getElementById('session-display-title');
    const turnCounter = document.getElementById('session-turn-counter');
    const reasoningChip = document.querySelector('#reasoning-trace .reasoning-chip-label');

    const shortId = this.activeSessionId ? this.activeSessionId.slice(0, 8) : 'New';

    if (activeIndicator) {
      activeIndicator.textContent = `Session: ${shortId}`;
    }

    if (displayTitle) {
      displayTitle.textContent = this.activeSessionId
        ? `${this.sessionTitle} (${shortId})`
        : this.sessionTitle;
    }

    if (turnCounter) {
      turnCounter.textContent = `${this.turnCount} turn${this.turnCount === 1 ? '' : 's'}`;
    }

    if (reasoningChip) {
      reasoningChip.textContent = 'Agent Reasoning Active';
    }
  },

  formatSessionTimestamp(isoStr) {
    if (!isoStr) return 'Active';
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) return 'Saved';
    const now = new Date();
    if (d.toDateString() === now.toDateString()) {
      return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    }
    return d.toLocaleDateString([], { month: 'short', day: 'numeric' });
  },

  renderSessionsList() {
    const listEl = document.getElementById('chat-sessions-list');
    const summaryEl = document.getElementById('history-summary-pill');
    if (!listEl) return;

    if (!this.canUseSessions()) {
      if (summaryEl) summaryEl.textContent = 'Showcase';
      listEl.innerHTML = '';
      const showcaseItem = document.createElement('div');
      showcaseItem.className = 'chat-session-item is-active';
      showcaseItem.innerHTML =
        `<div class="chat-session-main" style="cursor: default;">` +
        `<svg class="chat-session-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>` +
        `<div class="chat-session-info"><span class="chat-session-title">Showcase Session</span><span class="chat-session-meta">In-browser · ${this.turnCount} turn${this.turnCount === 1 ? '' : 's'}</span></div>` +
        `</div>`;
      listEl.appendChild(showcaseItem);
      return;
    }

    const sessions = Array.isArray(this.sessions) ? this.sessions : [];
    if (summaryEl) {
      summaryEl.textContent = `${sessions.length} ${sessions.length === 1 ? 'chat' : 'chats'}`;
    }

    listEl.innerHTML = '';
    if (sessions.length === 0) {
      listEl.innerHTML = '<p class="text-dim text-sm">No conversations yet.</p>';
      return;
    }

    sessions.forEach((sess) => {
      if (!sess || !sess.id) return;
      const isActive = sess.id === this.activeSessionId;
      const item = document.createElement('div');
      item.className = isActive ? 'chat-session-item is-active' : 'chat-session-item';
      item.dataset.sessionId = sess.id;

      const mainBtn = document.createElement('button');
      mainBtn.type = 'button';
      mainBtn.className = 'chat-session-main';
      mainBtn.title = sess.title || 'Investigation Session';
      const tsLabel = this.formatSessionTimestamp(sess.updated_at || sess.created_at);
      const shortId = sess.id.slice(0, 6);
      mainBtn.innerHTML =
        `<svg class="chat-session-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg>` +
        `<div class="chat-session-info">` +
        `<span class="chat-session-title">${escapeHtml(sess.title || 'Investigation Session')}</span>` +
        `<span class="chat-session-meta">${escapeHtml(shortId)} · ${escapeHtml(tsLabel)}</span>` +
        `</div>`;

      mainBtn.addEventListener('click', async () => {
        if (sess.id === this.activeSessionId) return;
        abortActiveQuery();
        this.sessionTitle = sess.title || 'Investigation Session';
        await this.loadSession(sess.id);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'chat-session-delete-btn';
      delBtn.title = 'Delete conversation';
      delBtn.setAttribute('aria-label', `Delete ${sess.title || 'conversation'}`);
      delBtn.innerHTML = SVG_ICONS.trash;
      delBtn.addEventListener('click', async (e) => {
        e.stopPropagation();
        await this.deleteSession(sess.id);
      });

      item.appendChild(mainBtn);
      item.appendChild(delBtn);
      listEl.appendChild(item);
    });
  },

  async loadSessionsList() {
    if (!this.canUseSessions()) {
      this.sessions = [];
      this.renderSessionsList();
      return [];
    }

    try {
      const res = await fetch('/api/chat/sessions?limit=30', {
        headers: getAuthHeaders(),
      });
      if (res.ok) {
        const raw = await safeParseJson(res);
        this.sessions = Array.isArray(raw) ? raw : (Array.isArray(raw.sessions) ? raw.sessions : []);
        this.renderSessionsList();
        return this.sessions;
      }
    } catch (err) {
      console.warn('Failed to refresh chat history list:', err);
    }
    return this.sessions;
  },

  async deleteSession(sessionId) {
    if (!this.canUseSessions() || !sessionId) return;
    try {
      const res = await fetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}`, {
        method: 'DELETE',
        headers: getAuthHeaders(),
      });
      if (!res.ok && res.status !== 404) return;
      const wasActive = this.activeSessionId === sessionId;
      if (wasActive) {
        abortActiveQuery();
        this.clearSession();
        this.resetChatHistoryUI();
      }
      const remaining = await this.loadSessionsList();
      if (wasActive) {
        if (remaining && remaining.length > 0) {
          this.sessionTitle = remaining[0].title || 'Investigation Session';
          await this.loadSession(remaining[0].id);
        } else {
          await this.createNewSession('Investigation Session');
        }
      }
    } catch (err) {
      console.error('Failed to delete session:', err);
    }
  },

  async syncSession() {
    if (!this.canUseSessions()) {
      this.renderSessionsList();
      return;
    }

    if (this.activeSessionId) {
      const loaded = await this.loadSession(this.activeSessionId);
      if (loaded) {
        await this.loadSessionsList();
        return;
      }
      this.activeSessionId = null;
      safeStorageRemove('rag_active_session_id');
    }

    const sessions = await this.loadSessionsList();
    if (sessions.length > 0) {
      const first = sessions[0];
      this.sessionTitle = first.title || 'Investigation Session';
      const ok = await this.loadSession(first.id);
      if (ok) {
        this.renderSessionsList();
        return;
      }
    }

    await this.createNewSession('Investigation Session');
  },

  async createNewSession(customTitle = 'Investigation Session') {
    if (!this.canUseSessions()) {
      this.clearSession();
      this.resetChatHistoryUI();
      this.renderSessionsList();
      return;
    }

    try {
      const res = await fetch('/api/chat/sessions', {
        method: 'POST',
        headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
        body: JSON.stringify({ title: customTitle }),
      });

      if (res.ok) {
        const data = await safeParseJson(res);
        this.activeSessionId = data.id;
        this.sessionTitle = data.title || customTitle;
        this.turnCount = 0;
        safeStorageSet('rag_active_session_id', data.id);
        this.resetChatHistoryUI();
        this.updateHeaderUI();
        await this.loadSessionsList();
      }
    } catch (err) {
      console.error('Failed to create new session:', err);
    }
  },

  async loadSession(sessionId) {
    if (!this.canUseSessions() || !sessionId) return false;

    try {
      const res = await fetch(`/api/chat/sessions/${encodeURIComponent(sessionId)}/messages`, {
        headers: getAuthHeaders(),
      });

      if (!res.ok) {
        if (res.status === 404 || res.status === 403) {
          if (this.activeSessionId === sessionId) {
            this.activeSessionId = null;
            safeStorageRemove('rag_active_session_id');
            this.updateHeaderUI();
          }
        }
        return false;
      }

      const raw = await safeParseJson(res);
      const messages = Array.isArray(raw) ? raw : (Array.isArray(raw.messages) ? raw.messages : []);
      if (raw && raw.session && raw.session.title) {
        this.sessionTitle = raw.session.title;
      }
      if (Array.isArray(messages)) {
        this.activeSessionId = sessionId;
        safeStorageSet('rag_active_session_id', sessionId);
        this.renderHistory(messages);
        this.updateHeaderUI();
        this.renderSessionsList();
        return true;
      }
      return false;
    } catch (err) {
      console.error('Failed to load session messages:', err);
      return false;
    }
  },

  renderHistory(messages) {
    const chatHistory = document.getElementById('chat-history');
    if (!chatHistory) return;

    chatHistory.innerHTML = '';

    if (!messages || messages.length === 0) {
      this.turnCount = 0;
      this.resetChatHistoryUI();
      return;
    }

    let userTurns = 0;
    messages.forEach((msg) => {
      const role = (msg.role || '').toLowerCase();
      if (role === 'user') {
        userTurns += 1;
        appendUserMessage(msg.content);
      } else if (role === 'assistant') {
        const msgDiv = document.createElement('div');
        msgDiv.className = 'msg msg-ai';

        const contentWrapper = document.createElement('div');
        contentWrapper.innerHTML = formatMarkdownToHtml(msg.content || '');
        msgDiv.appendChild(contentWrapper);

        if (Array.isArray(msg.citations) && msg.citations.length > 0) {
          const citEl = buildCitationsElement(msg.citations);
          if (citEl) msgDiv.appendChild(citEl);
        }

        chatHistory.appendChild(msgDiv);
      }
    });

    this.turnCount = userTurns;
    chatHistory.scrollTop = chatHistory.scrollHeight;
  },

  resetChatHistoryUI() {
    renderChatEmptyState(
      'Select specific files on the left to narrow retrieval scope, or ask across all accessible documents.'
    );
  },

  onQueryCompleted(data) {
    if (data && data.session_id) {
      this.activeSessionId = data.session_id;
      safeStorageSet('rag_active_session_id', data.session_id);
    }
    this.turnCount += 1;
    this.updateHeaderUI();
    if (this.canUseSessions()) {
      this.loadSessionsList();
    } else {
      this.renderSessionsList();
    }

    if (data && Array.isArray(data.reasoning_trace)) {
      const reasoningChip = document.querySelector('#reasoning-trace .reasoning-chip-label');
      if (reasoningChip) {
        reasoningChip.textContent = `${data.reasoning_trace.length} steps · ${getReasoningStatusLabel(data)}`;
      }
    }
  },

  clearSession() {
    this.activeSessionId = null;
    this.turnCount = 0;
    this.sessionTitle = 'Investigation Session';
    safeStorageRemove('rag_active_session_id');
    this.updateHeaderUI();
  },
};

// ---------------------------------------------------------------------------
// 7. REAL-TIME OBSERVABILITY DRAWER CONTROLLER
// ---------------------------------------------------------------------------
function setMetricText(metricKey, value) {
  const el = document.querySelector(`[data-metric="${metricKey}"]`);
  if (el) {
    el.textContent = value;
  }
}

function showMetricsBanner(message) {
  const banner = document.getElementById('metrics-status-banner');
  const textEl = document.getElementById('metrics-status-text');
  if (!banner || !textEl) return;
  if (message) {
    textEl.textContent = message;
    banner.classList.remove('hidden');
  } else {
    textEl.textContent = '';
    banner.classList.add('hidden');
  }
}

async function loadMetrics() {
  if (state.capabilities && !state.capabilities.metrics_enabled) {
    showMetricsBanner('Observability metrics are unavailable in Cloud Showcase static mode.');
    return;
  }

  try {
    const orgParam =
      state.currentUser && state.currentUser.org_id
        ? `?org_id=${encodeURIComponent(state.currentUser.org_id)}`
        : '';
    const res = await fetch(`/api/metrics${orgParam}`, {
      headers: getAuthHeaders(),
    });
    if (!res.ok) {
      showMetricsBanner(`Observability metrics unavailable (HTTP ${res.status}).`);
      return;
    }

    const data = await safeParseJson(res);
    showMetricsBanner(null);
    const latencies = data.latencies || {};
    const stages = ['total', 'embed', 'search', 'rerank', 'llm'];

    stages.forEach((stage) => {
      const stats = latencies[stage] || {};
      setMetricText(`${stage}_p50`, `${Number(stats.p50 || 0).toFixed(1)}ms`);
      setMetricText(`${stage}_p90`, `${Number(stats.p90 || 0).toFixed(1)}ms`);
      setMetricText(`${stage}_p95`, `${Number(stats.p95 || 0).toFixed(1)}ms`);
      setMetricText(`${stage}_avg`, `${Number(stats.avg || 0).toFixed(1)}ms`);
    });

    const tokens = data.tokens || {};
    setMetricText('tokens_prompt', String(tokens.prompt_tokens || 0));
    setMetricText('tokens_completion', String(tokens.completion_tokens || 0));
    setMetricText('tokens_total', String(tokens.total_tokens || 0));

    const costs = data.costs || {};
    const usd = Number(costs.total_estimated_cost_usd || 0).toFixed(6);
    setMetricText('estimated_cost', `$${usd}`);

    const totalQueries = data.total_queries || 0;
    const abstainedQueries = data.abstained_queries || 0;
    const rawRate = Number(data.abstention_rate || 0);
    const ratePct = rawRate <= 1 && totalQueries > 0 ? (rawRate * 100).toFixed(1) : rawRate.toFixed(1);

    setMetricText('total_queries', String(totalQueries));
    setMetricText('abstained_count', String(abstainedQueries));
    setMetricText('abstention_rate', `${ratePct}%`);
  } catch (err) {
    console.error('Failed to fetch observability metrics:', err);
    showMetricsBanner('Network error while fetching observability metrics.');
  }
}

// ---------------------------------------------------------------------------
// 8. INITIALIZATION & DOM EVENT WIRING
// ---------------------------------------------------------------------------
function isCloudShowcase() {
  return Boolean(state.capabilities && state.capabilities.mode === 'static_showcase');
}

function applyCapabilitiesUI() {
  const staticMode = isCloudShowcase();
  document.body.classList.toggle('is-cloud-showcase', staticMode);

  const badge = document.getElementById('showcase-badge');
  if (badge) badge.style.display = staticMode ? 'inline-flex' : 'none';

  const banner = document.getElementById('cloud-demo-banner');
  if (banner) banner.style.display = staticMode ? 'flex' : 'none';

  const title = document.querySelector('.brand-title-row h1');
  if (title) {
    title.textContent = staticMode ? 'Prism-RAG' : 'Prism-RAG Enterprise Studio';
  }

  const streamPill = document.getElementById('streaming-indicator');
  if (streamPill) {
    const label = streamPill.querySelector('.stream-label');
    if (label) {
      label.textContent = staticMode ? 'Client Showcase' : 'SSE Stream Active';
    }
  }

  if (staticMode) {
    selectProviderEngine('gemini');
    const modelBadge = document.getElementById('active-model-badge');
    if (modelBadge) modelBadge.textContent = 'gemini-3.5-flash';
  }

  syncVisibilityRolesFieldset();
  updateSidebarSummaries();

  if (state.currentUser) {
    applyRolePermissions(state.currentUser);
  }
}

function detectCloudShowcase() {
  applyCapabilitiesUI();
}

async function probeBackendCapabilities() {
  if (document.querySelector('meta[name="prism-mode"]')?.content === 'static_showcase') {
    return enableStaticShowcase();
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 2500);
  try {
    const res = await fetch('/api/capabilities', {
      cache: 'no-store',
      signal: controller.signal,
    });
    // Only an absent endpoint signals the legacy static file server.
    if (res.status === 404) return enableStaticShowcase();
    if (!res.ok) throw new Error('Capability request failed (HTTP ' + res.status + ')');
    const contentType = (res.headers.get('content-type') || '').toLowerCase();
    if (contentType.includes('application/json')) {
      const caps = await safeParseJson(res);
      if (caps && typeof caps.mode === 'string') {
        state.capabilities = {
          mode: caps.mode,
          auth_enabled: Boolean(caps.auth_enabled),
          upload_enabled: caps.upload_enabled !== false,
          stream_enabled: caps.stream_enabled !== false,
          sessions_enabled: caps.sessions_enabled !== false,
          metrics_enabled: caps.metrics_enabled !== false,
          team_enabled: caps.team_enabled !== false,
          storage_config_enabled: caps.storage_config_enabled !== false,
        };
        state.capabilitiesLoaded = true;
        return state.capabilities;
      }
    }
    throw new Error('Invalid capability response');
  } finally {
    clearTimeout(timeoutId);
  }
}

function enableStaticShowcase() {
  state.capabilities = {
    mode: 'static_showcase',
    auth_enabled: false,
    upload_enabled: true,
    stream_enabled: false,
    sessions_enabled: false,
    metrics_enabled: false,
    team_enabled: false,
    storage_config_enabled: false,
  };
  state.capabilitiesLoaded = true;
  return state.capabilities;
}

function selectProviderEngine(providerName) {
  if (!providerName) return;
  state.provider = providerName;
  document.querySelectorAll('#provider-selector .toggle-btn[data-provider]').forEach((b) => {
    const isMatch = b.dataset.provider === providerName;
    b.classList.toggle('active', isMatch);
    const radio = b.querySelector('input[type="radio"]');
    if (radio) radio.checked = isMatch;
  });
  updateSidebarSummaries();
}

function syncGeminiKeyFromInput(autoSelectGemini = true) {
  const geminiInput = document.getElementById('gemini-api-key');
  if (!geminiInput) return state.geminiApiKey;
  const key = geminiInput.value.trim();
  state.geminiApiKey = key;
  if (key) {
    safeStorageSet('rag_gemini_api_key', key);
    if (autoSelectGemini && key.length >= 10) {
      selectProviderEngine('gemini');
    }
  } else {
    safeStorageRemove('rag_gemini_api_key');
  }
  updateGeminiKeyStatusUI();
  return key;
}

async function submitGroundedQuery(rawText, options = {}) {
  const text = String(rawText || '').trim();
  const queryInput = document.getElementById('query-input');
  const sendBtn = document.getElementById('send-btn');
  const metricsDrawer = document.getElementById('metrics-drawer');
  if (!text) return;

  if (state.isSubmittingQuery) {
    abortActiveQuery();
  }

  const submissionSeq = (state.querySeq = (state.querySeq || 0) + 1);
  state.isSubmittingQuery = true;
  if (sendBtn) sendBtn.disabled = true;
  if (!options.skipUserEcho) {
    appendUserMessage(text);
  }

  try {
    syncGeminiKeyFromInput(false);
    const queryBody = {
      query: text,
      mode: state.mode,
      provider: state.provider,
    };
    const selectedHashes = getActiveSelectedFileHashes();
    if (selectedHashes.length > 0) {
      queryBody.file_hashes = selectedHashes;
    }
    if (state.geminiApiKey && state.geminiApiKey.trim()) {
      queryBody.api_key = state.geminiApiKey.trim();
    }
    if (ChatSessionController.activeSessionId && ChatSessionController.canUseSessions()) {
      queryBody.session_id = ChatSessionController.activeSessionId;
    }

    await streamQueryResponse(queryBody);
    if (metricsDrawer && !metricsDrawer.classList.contains('hidden')) {
      await loadMetrics();
    }
  } catch (err) {
    if (!err || err.name !== 'AbortError') {
      console.error('Query execution error:', err);
    }
  } finally {
    if (state.querySeq === submissionSeq) {
      state.isSubmittingQuery = false;
      if (sendBtn) sendBtn.disabled = false;
      if (queryInput) queryInput.focus();
    }
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  const dropZone = document.getElementById('drop-zone');
  const fileInput = document.getElementById('file-input');
  const docScopeClearBtn = document.getElementById('doc-scope-clear-btn');
  if (docScopeClearBtn) {
    docScopeClearBtn.addEventListener('click', () => clearDocumentScope());
  }

  // Option A: Sidebar Toggle & Motion.dev Collapsible Accordions
  const toggleSidebarBtn = document.getElementById('toggle-sidebar-btn');
  const appContainer = document.querySelector('.app-container');
  if (toggleSidebarBtn && appContainer) {
    toggleSidebarBtn.addEventListener('click', () => {
      const collapsed = appContainer.classList.toggle('sidebar-collapsed');
      toggleSidebarBtn.setAttribute('aria-expanded', collapsed ? 'false' : 'true');
    });
  }

  document.querySelectorAll('.accordion-section').forEach((sec) => {
    const trigger = sec.querySelector('.accordion-trigger');
    if (trigger) {
      trigger.addEventListener('click', () => toggleAccordionSection(sec));
    }
  });

  // Option C1: Catalog Filename Filter & Select All
  const docFilterInput = document.getElementById('doc-filter-input');
  const docFilterClearBtn = document.getElementById('doc-filter-clear-btn');
  const docSelectAllBtn = document.getElementById('doc-select-all-btn');
  if (docFilterInput) {
    docFilterInput.addEventListener('input', () => {
      state.docFilterQuery = docFilterInput.value || '';
      if (docFilterClearBtn) {
        docFilterClearBtn.classList.toggle('hidden', !state.docFilterQuery.trim());
      }
      renderDocumentCards(state.loadedDocs || [], true);
    });
  }
  if (docFilterClearBtn && docFilterInput) {
    docFilterClearBtn.addEventListener('click', () => {
      docFilterInput.value = '';
      state.docFilterQuery = '';
      docFilterClearBtn.classList.add('hidden');
      renderDocumentCards(state.loadedDocs || [], true);
      docFilterInput.focus();
    });
  }
  if (docSelectAllBtn) {
    docSelectAllBtn.addEventListener('click', () => selectAllVisibleDocs());
  }

  document.querySelectorAll('#doc-roles input[type="checkbox"]').forEach((cb) => {
    cb.addEventListener('change', () => animateCheckboxElement(cb));
  });

  updateSidebarSummaries();
  renderComposerFilesStrip();
  const modeBtns = document.querySelectorAll('#mode-selector .pill-btn[data-mode]');
  const providerBtns = document.querySelectorAll('#provider-selector .toggle-btn[data-provider]');
  const personaBtns = document.querySelectorAll('.persona-btn[data-persona]');
  const docVisibility = document.getElementById('doc-visibility');
  const queryForm = document.getElementById('query-form');
  const queryInput = document.getElementById('query-input');
  const sendBtn = document.getElementById('send-btn');

  const metricsDrawer = document.getElementById('metrics-drawer');
  const toggleMetricsBtn = document.getElementById('toggle-metrics-btn');
  const closeMetricsBtn = document.getElementById('close-metrics-btn');
  const refreshMetricsBtn = document.getElementById('refresh-metrics-btn');
  const resetMetricsBtn = document.getElementById('reset-metrics-btn');
  const drawerBackdrop = metricsDrawer ? metricsDrawer.querySelector('.drawer-backdrop') : null;

  if (docVisibility) {
    docVisibility.addEventListener('change', () => syncVisibilityRolesFieldset());
    document.querySelectorAll('#doc-visibility-selector .vis-seg-btn[data-visibility]').forEach((btn) => {
      btn.addEventListener('click', () => {
        if (btn.disabled) return;
        docVisibility.value = btn.dataset.visibility || 'ORG';
        syncVisibilityRolesFieldset();
      });
    });
    syncVisibilityRolesFieldset();
  }

  // 1. Persona Switcher Controls
  personaBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const personaKey = btn.dataset.persona;
      if (personaKey) {
        loginPersona(personaKey);
      }
    });
  });

  // 2. Retrieval Mode Pills
  modeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      modeBtns.forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.mode = btn.dataset.mode || 'hybrid_rerank';
      updateSidebarSummaries();
    });
  });

  // 3. LLM Provider Toggles
  providerBtns.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      selectProviderEngine(btn.dataset.provider || 'lmstudio');
    });
  });

  // 4. Drag and Drop File Upload
  if (dropZone && fileInput) {
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach((eventName) => {
      dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
      });
    });

    ['dragenter', 'dragover'].forEach((eventName) => {
      dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'));
    });

    ['dragleave', 'drop'].forEach((eventName) => {
      dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'));
    });

    dropZone.addEventListener('drop', (e) => {
      if (e.dataTransfer && e.dataTransfer.files) {
        handleFiles(e.dataTransfer.files);
      }
    });

    dropZone.addEventListener('click', () => {
      if (!fileInput.disabled) {
        fileInput.click();
      }
    });

    fileInput.addEventListener('change', function () {
      handleFiles(this.files);
      this.value = '';
    });
  }

  // 5. Grounded Query Submission
  if (queryForm && queryInput && sendBtn) {
    queryForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const text = queryInput.value.trim();
      if (!text) return;

      queryInput.value = '';
      await submitGroundedQuery(text);
    });
  }

  // Upload status card dismiss control
  const uploadDismissBtn = document.getElementById('upload-dismiss-btn');
  if (uploadDismissBtn) {
    uploadDismissBtn.addEventListener('click', () => {
      const statusCard = document.getElementById('upload-status-card');
      if (statusCard) statusCard.classList.add('hidden');
      const queueList = document.getElementById('upload-queue-list');
      if (queueList) queueList.innerHTML = '';
      Object.keys(state.uploadQueue).forEach((k) => {
        const st = (state.uploadQueue[k].status || '').toUpperCase();
        if (st === 'COMPLETED' || st === 'FAILED') {
          delete state.uploadQueue[k];
        }
      });
    });
  }

  // 6. Starter Prompt Chips (Event Delegation)
  const chatHistoryEl = document.getElementById('chat-history');
  if (chatHistoryEl) {
    chatHistoryEl.addEventListener('click', async (e) => {
      const starterBtn = e.target.closest('.starter-prompt-btn[data-prompt]');
      if (!starterBtn) return;
      const promptText = starterBtn.dataset.prompt || '';
      if (!promptText.trim()) return;
      await submitGroundedQuery(promptText);
    });
  }

  // 7. Cloud Gemini API Key Configuration Controls
  const geminiInput = document.getElementById('gemini-api-key');
  const saveGeminiKeyBtn = document.getElementById('save-gemini-key-btn');
  if (geminiInput) {
    geminiInput.value = state.geminiApiKey;
    if (state.geminiApiKey && state.geminiApiKey.trim().length >= 10) {
      selectProviderEngine('gemini');
    }
    geminiInput.addEventListener('input', () => {
      syncGeminiKeyFromInput(true);
    });
    geminiInput.addEventListener('change', () => {
      syncGeminiKeyFromInput(true);
    });
    geminiInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        if (saveGeminiKeyBtn) saveGeminiKeyBtn.click();
      }
    });
  }

  if (saveGeminiKeyBtn && geminiInput) {
    saveGeminiKeyBtn.addEventListener('click', async () => {
      syncGeminiKeyFromInput(true);
      await checkLlmStatus();
    });
  }

  updateGeminiKeyStatusUI();

  // 8. Observability Metrics Drawer
  if (toggleMetricsBtn && metricsDrawer) {
    toggleMetricsBtn.addEventListener('click', async () => {
      const willOpen = metricsDrawer.classList.contains('hidden');
      metricsDrawer.classList.toggle('hidden');
      if (willOpen) {
        await loadMetrics();
      }
    });
  }

  if (closeMetricsBtn && metricsDrawer) {
    closeMetricsBtn.addEventListener('click', () => {
      metricsDrawer.classList.add('hidden');
    });
  }

  if (drawerBackdrop && metricsDrawer) {
    drawerBackdrop.addEventListener('click', () => {
      metricsDrawer.classList.add('hidden');
    });
  }

  if (refreshMetricsBtn) {
    refreshMetricsBtn.addEventListener('click', () => {
      loadMetrics();
    });
  }

  if (resetMetricsBtn) {
    resetMetricsBtn.addEventListener('click', async () => {
      try {
        const res = await fetch('/api/metrics', {
          method: 'DELETE',
          headers: getAuthHeaders(),
        });
        if (res.ok) {
          await loadMetrics();
        }
      } catch (err) {
        console.error('Failed to reset observability metrics:', err);
      }
    });
  }

  // 9. Profile Drawer & User Settings Controls
  const userProfileBtn = document.getElementById('user-profile-btn');
  const profileDrawer = document.getElementById('profile-drawer');
  const closeProfileBtn = document.getElementById('close-profile-btn');
  const profileDrawerBackdrop = document.getElementById('profile-drawer-backdrop');
  const signOutBtn = document.getElementById('sign-out-btn');

  if (userProfileBtn && profileDrawer) {
    const openProfileToSection = async (focusSectionId = null) => {
      profileDrawer.classList.remove('hidden');
      if (state.currentUser) {
        updateProfileDrawer(state.currentUser);
        await loadStorageStatus();
      }
      if (focusSectionId) {
        const targetSec = document.getElementById(focusSectionId);
        if (targetSec) {
          targetSec.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
          targetSec.classList.add('is-highlighted');
          setTimeout(() => targetSec.classList.remove('is-highlighted'), 1400);
        }
      }
    };

    userProfileBtn.addEventListener('click', async () => {
      const willOpen = profileDrawer.classList.contains('hidden');
      if (willOpen) {
        await openProfileToSection(null);
      } else {
        profileDrawer.classList.add('hidden');
      }
    });

    const composerModelTrigger = document.getElementById('composer-model-trigger');
    if (composerModelTrigger) {
      composerModelTrigger.addEventListener('click', async () => {
        await openProfileToSection('engine-config-section');
      });
    }
  }

  if (closeProfileBtn && profileDrawer) {
    closeProfileBtn.addEventListener('click', () => {
      profileDrawer.classList.add('hidden');
    });
  }

  if (profileDrawerBackdrop && profileDrawer) {
    profileDrawerBackdrop.addEventListener('click', () => {
      profileDrawer.classList.add('hidden');
    });
  }

  // Storage Engine Toggle Buttons
  const storageLocalBtn = document.getElementById('storage-mode-local-btn');
  const storageCloudBtn = document.getElementById('storage-mode-cloud-btn');
  const cloudStorageFields = document.getElementById('cloud-storage-fields');
  const testStorageBtn = document.getElementById('test-storage-btn');
  const saveStorageBtn = document.getElementById('save-storage-btn');
  const storageTestStatus = document.getElementById('storage-test-status');
  const cloudQdrantUrl = document.getElementById('cloud-qdrant-url');
  const cloudQdrantKey = document.getElementById('cloud-qdrant-key');
  const cloudDbUrl = document.getElementById('cloud-database-url');

  if (storageLocalBtn && storageCloudBtn) {
    storageLocalBtn.addEventListener('click', () => {
      state.storageMode = 'local';
      storageLocalBtn.classList.add('active');
      storageCloudBtn.classList.remove('active');
      if (cloudStorageFields) cloudStorageFields.classList.add('hidden');
    });

    storageCloudBtn.addEventListener('click', () => {
      state.storageMode = 'cloud';
      storageCloudBtn.classList.add('active');
      storageLocalBtn.classList.remove('active');
      if (cloudStorageFields) cloudStorageFields.classList.remove('hidden');
    });
  }

  if (testStorageBtn) {
    testStorageBtn.addEventListener('click', async () => {
      if (state.capabilities && !state.capabilities.storage_config_enabled) {
        if (storageTestStatus) {
          storageTestStatus.textContent = 'Storage configuration requires full-stack local backend.';
          storageTestStatus.className = 'storage-test-status error';
          storageTestStatus.classList.remove('hidden');
        }
        return;
      }
      if (storageTestStatus) {
        storageTestStatus.textContent = 'Testing connection endpoints...';
        storageTestStatus.className = 'storage-test-status';
        storageTestStatus.classList.remove('hidden');
      }
      try {
        const payload = {
          cloud_qdrant_url: cloudQdrantUrl ? cloudQdrantUrl.value.trim() : '',
          cloud_qdrant_api_key: cloudQdrantKey ? cloudQdrantKey.value.trim() : '',
          cloud_database_url: cloudDbUrl ? cloudDbUrl.value.trim() : '',
        };
        const res = await fetch('/api/config/test-storage-connection', {
          method: 'POST',
          headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(payload),
        });
        const data = await safeParseJson(res);
        if (res.ok && data.status === 'success') {
          storageTestStatus.textContent = data.message || 'Connection test successful! Storage endpoints verified.';
          storageTestStatus.className = 'storage-test-status success';
        } else {
          storageTestStatus.textContent = data.message || data.detail || 'Connection test failed. Check endpoint parameters.';
          storageTestStatus.className = 'storage-test-status error';
        }
      } catch (err) {
        console.error('Storage test error:', err);
        if (storageTestStatus) {
          storageTestStatus.textContent = 'Network error testing storage connection.';
          storageTestStatus.className = 'storage-test-status error';
        }
      }
    });
  }

  if (saveStorageBtn) {
    saveStorageBtn.addEventListener('click', async () => {
      if (state.capabilities && !state.capabilities.storage_config_enabled) {
        if (storageTestStatus) {
          storageTestStatus.textContent = 'Storage configuration requires full-stack local backend.';
          storageTestStatus.className = 'storage-test-status error';
          storageTestStatus.classList.remove('hidden');
        }
        return;
      }
      if (storageTestStatus) {
        storageTestStatus.textContent = 'Saving storage configuration...';
        storageTestStatus.className = 'storage-test-status';
        storageTestStatus.classList.remove('hidden');
      }
      try {
        const payload = {
          storage_mode: state.storageMode || 'local',
          cloud_qdrant_url: cloudQdrantUrl ? cloudQdrantUrl.value.trim() : '',
          cloud_qdrant_api_key: cloudQdrantKey ? cloudQdrantKey.value.trim() : '',
          cloud_database_url: cloudDbUrl ? cloudDbUrl.value.trim() : '',
        };
        const res = await fetch('/api/config/storage-mode', {
          method: 'POST',
          headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
          body: JSON.stringify(payload),
        });
        const data = await safeParseJson(res);
        if (res.ok) {
          storageTestStatus.textContent = `Storage configuration saved (${(state.storageMode || 'local').toUpperCase()}).`;
          storageTestStatus.className = 'storage-test-status success';
        } else {
          storageTestStatus.textContent = data.detail || 'Failed to save storage mode.';
          storageTestStatus.className = 'storage-test-status error';
        }
      } catch (err) {
        console.error('Storage save error:', err);
        if (storageTestStatus) {
          storageTestStatus.textContent = 'Network error saving storage mode.';
          storageTestStatus.className = 'storage-test-status error';
        }
      }
    });
  }

  // Sign Out / Session Reset Button
  if (signOutBtn) {
    signOutBtn.addEventListener('click', async () => {
      abortActiveQuery();
      safeStorageRemove('rag_access_token');
      state.token = null;
      clearAllPollingIntervals();
      ChatSessionController.clearSession();
      if (profileDrawer) profileDrawer.classList.add('hidden');

      // When auth is disabled or in static showcase, never lock behind login gate
      if (!state.capabilities || state.capabilities.auth_enabled !== true) {
        const label = isCloudShowcase() ? 'Cloud Showcase' : 'Open Access';
        activateOpenSession(resolveDemoPersonaUser('admin_default'), 'admin_default', label);
        ChatSessionController.resetChatHistoryUI();
        await loadDocumentCatalog();
        if (ChatSessionController.canUseSessions()) {
          await ChatSessionController.syncSession();
        }
        return;
      }

      state.currentUser = null;
      setConnectionStatus(false, 'Signed Out');
      const badge = document.getElementById('active-user-badge');
      if (badge) {
        badge.innerHTML = `
          <span class="badge-email">Signed Out</span>
        `;
      }
      const avatarInitials = document.getElementById('avatar-initials');
      if (avatarInitials) avatarInitials.textContent = '--';

      const docList = document.getElementById('doc-list');
      if (docList) {
        docList.innerHTML = `
          <div class="empty-state">
            <p class="text-dim text-sm">Please sign in to view documents.</p>
          </div>
        `;
      }

      const chatHistory = document.getElementById('chat-history');
      if (chatHistory) {
        chatHistory.innerHTML = `
          <div class="empty-state">
            <div class="icon-pulse">
              ${SVG_ICONS.shield}
            </div>
            <h2>Session Ended</h2>
            <p>You have signed out. Please authenticate via Enterprise Login Gate to continue.</p>
          </div>
        `;
      }

      const overlay = document.getElementById('login-gate-overlay');
      if (overlay) overlay.classList.remove('hidden');
    });
  }

  // 10. Enterprise Login Gate & Dual-Mode Recovery Controller
  const LoginGateController = {
    overlay: document.getElementById('login-gate-overlay'),
    loginForm: document.getElementById('login-form'),
    emailInput: document.getElementById('login-email'),
    passwordInput: document.getElementById('login-password'),
    rememberCheckbox: document.getElementById('login-remember-me'),
    errorMsg: document.getElementById('login-error-msg'),

    init() {
      this.wireListeners();
      this.checkStoredSession();
    },

    show() {
      if (this.overlay) this.overlay.classList.remove('hidden');
    },

    hide() {
      if (this.overlay) this.overlay.classList.add('hidden');
      if (this.errorMsg) {
        this.errorMsg.classList.add('hidden');
        this.errorMsg.textContent = '';
      }
    },

    async checkStoredSession() {
      const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
      if (isCloudShowcase() || !authEnforced) {
        safeStorageRemove('rag_access_token');
        state.token = null;
        const label = isCloudShowcase() ? 'Cloud Showcase' : 'Open Access';
        activateOpenSession(resolveDemoPersonaUser('admin_default'), 'admin_default', label);
        await loadDocumentCatalog();
        if (!isCloudShowcase()) {
          await ChatSessionController.syncSession();
          await checkLlmStatus();
        }
        return;
      }

      const savedToken = safeStorageGet('rag_access_token', null);
      const headers = savedToken ? { 'Authorization': `Bearer ${savedToken}` } : {};

      try {
        const res = await fetch('/api/auth/me', { headers });
        if (res.ok) {
          const user = await safeParseJson(res);
          if (user && user.email) {
            state.token = savedToken || null;
            activateOpenSession(
              user,
              null,
              state.capabilities.auth_enabled ? 'Connected' : 'Open Access'
            );
            await loadDocumentCatalog();
            await ChatSessionController.syncSession();
            await checkLlmStatus();
            return;
          }
        }

        if (isStrictAuthFailure(res)) {
          safeStorageRemove('rag_access_token');
          state.token = null;
          setConnectionStatus(false, 'Auth Error');
          this.show();
          return;
        }
      } catch (err) {
        console.warn('Open-access session check fallback:', err);
      }

      // Open-access / fallback mode: never block with Login Gate unless strict 401
      safeStorageRemove('rag_access_token');
      state.token = null;
      activateOpenSession(
        resolveDemoPersonaUser('admin_default'),
        'admin_default',
        state.capabilities.auth_enabled ? 'Connected' : 'Open Access'
      );
      await loadDocumentCatalog();
      await ChatSessionController.syncSession();
      await checkLlmStatus();
    },

    wireListeners() {
      // Password visibility toggle
      const togglePassBtn = document.getElementById('toggle-password-visibility-btn');
      if (togglePassBtn && this.passwordInput) {
        togglePassBtn.addEventListener('click', () => {
          const isPass = this.passwordInput.type === 'password';
          this.passwordInput.type = isPass ? 'text' : 'password';
          togglePassBtn.innerHTML = isPass
            ? '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"></path><line x1="1" y1="1" x2="23" y2="23"></line></svg>'
            : '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg>';
        });
      }

      // Quick-Fill Buttons
      const quickfillBtns = document.querySelectorAll('.quickfill-btn[data-quickfill]');
      quickfillBtns.forEach((btn) => {
        btn.addEventListener('click', () => {
          const key = btn.dataset.quickfill;
          const creds = DEMO_PERSONAS[key];
          if (creds && this.emailInput && this.passwordInput) {
            this.emailInput.value = creds.email;
            this.passwordInput.value = creds.password;
            if (this.errorMsg) {
              this.errorMsg.classList.add('hidden');
            }
          }
        });
      });

      // Login Form Submit
      if (this.loginForm) {
        this.loginForm.addEventListener('submit', async (e) => {
          e.preventDefault();
          const email = this.emailInput ? this.emailInput.value.trim() : '';
          const password = this.passwordInput ? this.passwordInput.value : '';
          const remember = this.rememberCheckbox ? this.rememberCheckbox.checked : true;
          const submitBtn = document.getElementById('login-submit-btn');

          if (!email || !password) return;

          const authEnforced = Boolean(state.capabilities && state.capabilities.auth_enabled === true);
          if (isCloudShowcase() || !authEnforced) {
            safeStorageRemove('rag_access_token');
            state.token = null;
            const matchedKey =
              Object.keys(DEMO_PERSONAS).find((k) => DEMO_PERSONAS[k].email === email) || null;
            const roleGuess = email.startsWith('manager')
              ? 'MANAGER'
              : email.startsWith('analyst')
                ? 'ANALYST'
                : email.startsWith('viewer')
                  ? 'VIEWER'
                  : 'ADMIN';
            const orgGuess = email.includes('tenant_b') ? 'tenant_b' : 'default_org';
            const visualUser = matchedKey
              ? resolveDemoPersonaUser(matchedKey)
              : {
                  id: `visual-${roleGuess.toLowerCase()}-${orgGuess}`,
                  email,
                  org_id: orgGuess,
                  role: roleGuess,
                  clearances:
                    roleGuess === 'ADMIN' || roleGuess === 'MANAGER'
                      ? ['PUBLIC', 'ORG', 'RESTRICTED']
                      : roleGuess === 'ANALYST'
                        ? ['PUBLIC', 'ORG']
                        : ['PUBLIC'],
                };
            activateOpenSession(
              visualUser,
              matchedKey,
              isCloudShowcase() ? 'Cloud Showcase' : 'Open Access'
            );
            await loadDocumentCatalog();
            if (!isCloudShowcase() && ChatSessionController.canUseSessions && ChatSessionController.canUseSessions()) {
              await ChatSessionController.syncSession();
            }
            this.hide();
            return;
          }

          if (this.errorMsg) {
            this.errorMsg.classList.add('hidden');
            this.errorMsg.textContent = '';
          }
          if (submitBtn) submitBtn.disabled = true;

          try {
            let res = await fetch('/api/auth/login', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ email, password }),
            });

            if (res.status === 401) {
              const isDemo = Object.values(DEMO_PERSONAS).some((p) => p.email === email);
              if (isDemo) {
                await fetch('/api/auth/seed', { method: 'POST' });
                res = await fetch('/api/auth/login', {
                  method: 'POST',
                  headers: { 'Content-Type': 'application/json' },
                  body: JSON.stringify({ email, password }),
                });
              }
            }

            const data = await safeParseJson(res);
            if (res.ok) {
              state.token = data.access_token;
              state.currentUser = data.user;

              if (remember) {
                safeStorageSet('rag_access_token', data.access_token);
              } else {
                safeStorageRemove('rag_access_token');
              }

              setConnectionStatus(true, 'Connected');
              updateActiveUserBadge(state.currentUser);
              applyRolePermissions(state.currentUser);
              await loadDocumentCatalog();
              await ChatSessionController.syncSession();
              this.hide();

              Object.entries(DEMO_PERSONAS).forEach(([k, creds]) => {
                if (creds.email === email) {
                  document.querySelectorAll('.persona-btn[data-persona]').forEach((b) => {
                    b.classList.toggle('active', b.dataset.persona === k);
                  });
                }
              });
            } else {
              if (this.errorMsg) {
                this.errorMsg.textContent = data.detail || 'Invalid email or password. Please try again.';
                this.errorMsg.classList.remove('hidden');
              }
            }
          } catch (err) {
            console.error('Login submit error:', err);
            if (this.errorMsg) {
              this.errorMsg.textContent = 'Network error while attempting to sign in.';
              this.errorMsg.classList.remove('hidden');
            }
          } finally {
            if (submitBtn) submitBtn.disabled = false;
          }
        });
      }

      // Forgot Password Navigation
      const forgotLink = document.getElementById('forgot-password-link');
      const backToLoginBtn = document.getElementById('back-to-login-btn');
      const loginView = document.getElementById('login-form-view');
      const forgotView = document.getElementById('forgot-password-view');

      if (forgotLink && loginView && forgotView) {
        forgotLink.addEventListener('click', () => {
          loginView.classList.add('hidden');
          forgotView.classList.remove('hidden');
          const resetEmail = document.getElementById('reset-email');
          if (resetEmail && this.emailInput && this.emailInput.value) {
            resetEmail.value = this.emailInput.value;
          }
        });
      }

      if (backToLoginBtn && loginView && forgotView) {
        backToLoginBtn.addEventListener('click', () => {
          forgotView.classList.add('hidden');
          loginView.classList.remove('hidden');
        });
      }

      // Forgot Password Token Generation
      const getResetTokenBtn = document.getElementById('generate-reset-token-btn');
      const resetEmailInput = document.getElementById('reset-email');
      const resetTokenInput = document.getElementById('reset-token-input');
      const resetStatusMsg = document.getElementById('reset-status-msg');

      if (getResetTokenBtn) {
        getResetTokenBtn.addEventListener('click', async () => {
          const email = resetEmailInput ? resetEmailInput.value.trim() : '';
          if (!email) {
            if (resetStatusMsg) {
              resetStatusMsg.textContent = 'Please enter your account email.';
              resetStatusMsg.className = 'login-msg error-msg';
              resetStatusMsg.classList.remove('hidden');
            }
            return;
          }

          try {
            getResetTokenBtn.disabled = true;
            const res = await fetch('/api/auth/forgot-password', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ email }),
            });
            const data = await safeParseJson(res);
            if (res.ok) {
              if (data.reset_token && resetTokenInput) {
                resetTokenInput.value = data.reset_token;
              }
              if (resetStatusMsg) {
                const hint = data.master_token_hint ? ` (Hint: ${data.master_token_hint})` : '';
                resetStatusMsg.textContent = `${data.message || 'Recovery token generated.'}${hint}`;
                resetStatusMsg.className = 'login-msg success-msg';
                resetStatusMsg.classList.remove('hidden');
              }
            } else {
              if (resetStatusMsg) {
                resetStatusMsg.textContent = data.detail || 'Failed to generate reset token.';
                resetStatusMsg.className = 'login-msg error-msg';
                resetStatusMsg.classList.remove('hidden');
              }
            }
          } catch (err) {
            console.error('Forgot password token error:', err);
            if (resetStatusMsg) {
              resetStatusMsg.textContent = 'Network error requesting reset token.';
              resetStatusMsg.className = 'login-msg error-msg';
              resetStatusMsg.classList.remove('hidden');
            }
          } finally {
            getResetTokenBtn.disabled = false;
          }
        });
      }

      // Reset Password Submit
      const resetSubmitBtn = document.getElementById('reset-password-submit-btn');
      const resetNewPassInput = document.getElementById('reset-new-password');

      if (resetSubmitBtn) {
        resetSubmitBtn.addEventListener('click', async () => {
          const email = resetEmailInput ? resetEmailInput.value.trim() : '';
          const token = resetTokenInput ? resetTokenInput.value.trim() : '';
          const newPassword = resetNewPassInput ? resetNewPassInput.value : '';

          if (!email || !token || !newPassword) {
            if (resetStatusMsg) {
              resetStatusMsg.textContent = 'Please fill in all reset fields.';
              resetStatusMsg.className = 'login-msg error-msg';
              resetStatusMsg.classList.remove('hidden');
            }
            return;
          }

          if (newPassword.length < 6) {
            if (resetStatusMsg) {
              resetStatusMsg.textContent = 'Password must be at least 6 characters.';
              resetStatusMsg.className = 'login-msg error-msg';
              resetStatusMsg.classList.remove('hidden');
            }
            return;
          }

          try {
            resetSubmitBtn.disabled = true;
            const res = await fetch('/api/auth/reset-password', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                email,
                reset_token: token,
                new_password: newPassword,
              }),
            });
            const data = await safeParseJson(res);
            if (res.ok) {
              if (resetStatusMsg) {
                resetStatusMsg.textContent = data.message || 'Password reset successfully! Returning to sign in...';
                resetStatusMsg.className = 'login-msg success-msg';
                resetStatusMsg.classList.remove('hidden');
              }
              if (this.emailInput) this.emailInput.value = email;
              if (this.passwordInput) this.passwordInput.value = newPassword;

              setTimeout(() => {
                if (forgotView && loginView) {
                  forgotView.classList.add('hidden');
                  loginView.classList.remove('hidden');
                }
              }, 1200);
            } else {
              if (resetStatusMsg) {
                resetStatusMsg.textContent = data.detail || 'Password reset failed.';
                resetStatusMsg.className = 'login-msg error-msg';
                resetStatusMsg.classList.remove('hidden');
              }
            }
          } catch (err) {
            console.error('Password reset submit error:', err);
            if (resetStatusMsg) {
              resetStatusMsg.textContent = 'Network error updating password.';
              resetStatusMsg.className = 'login-msg error-msg';
              resetStatusMsg.classList.remove('hidden');
            }
          } finally {
            resetSubmitBtn.disabled = false;
          }
        });
      }
    },
  };

  try {
    await probeBackendCapabilities();
  } catch (err) {
    console.error('Backend initialization failed:', err);
    const message = document.createElement('p');
    message.setAttribute('role', 'alert');
    message.textContent = 'Unable to connect to the server. Check your connection or sign-in and reload.';
    document.body.replaceChildren(message);
    return;
  }
  applyCapabilitiesUI();
  ChatSessionController.init();
  await LoginGateController.init();
});
