/**
 * ui.js — Shared UI helpers used by index.html and chat.html
 */

// ── Utilities ─────────────────────────────────────────────────────────────────

function spinnerHtml(label = 'Loading…') {
    return `<span class="spinner mr-2"></span>${label}`;
}

function extBadge(ext) {
    const cls = {
        '.pdf': 'ext-pdf',
        '.py': 'ext-py',
        '.cpp': 'ext-cpp',
        '.docx': 'ext-docx',
        '.txt': 'ext-txt',
    }[ext] || 'ext-txt';
    return `<span class="ext-badge ${cls}">${ext.replace('.', '').toUpperCase()}</span>`;
}

function sizeLabel(kb) {
    if (kb < 1024) return `${kb.toFixed(1)} KB`;
    return `${(kb / 1024).toFixed(2)} MB`;
}

// ── File Browser (index.html) ──────────────────────────────────────────────────

async function loadFiles(query = '') {
    const tbody = document.getElementById('file-table-body');
    const countEl = document.getElementById('file-count');
    if (!tbody) return;

    tbody.innerHTML = `<tr><td colspan="5" class="px-4 py-8 text-center">
    <span class="spinner"></span></td></tr>`;

    try {
        const r = await fetch(`/api/scanner/search?q=${encodeURIComponent(query)}&limit=200`);
        const d = await r.json();
        const files = d.results || [];

        countEl.textContent = `${files.length} file${files.length !== 1 ? 's' : ''}`;

        if (files.length === 0) {
            tbody.innerHTML = `<tr><td colspan="5" class="px-4 py-10 text-center text-surface-600 text-sm font-mono">
        ${query ? 'No files match your search.' : 'No files scanned yet. Run a scan above.'}</td></tr>`;
            return;
        }

        tbody.innerHTML = files.map(f => `
      <tr class="file-row ${f.is_indexed ? 'indexed-row' : ''}" data-id="${f.id}">
        <td class="px-4 py-2.5 text-center">
          <input type="checkbox" class="file-checkbox" data-id="${f.id}" onchange="updateSelectedCount()" />
        </td>
        <td class="px-3 py-2.5">
        // In loadFiles() inside the map, add this table cell:
        <td class="px-3 py-2.5 text-center hidden lg:table-cell">
           <button onclick="summarizeFile(${f.id}, '${f.name}')"
                class="text-xs font-mono px-2 py-1 rounded border border-surface-700 
                text-surface-400 hover:text-brand-400 hover:border-brand-700 transition-colors">
          ${f.summary ? '✓ View' : '+ Summary'}
           </button>
        </td>
          <span class="file-name text-sm font-medium text-surface-100 truncate max-w-xs block"
                title="${f.path}">${f.name}</span>
          <span class="text-xs text-surface-600 truncate block max-w-xs font-mono">${f.path}</span>
        </td>
        <td class="px-3 py-2.5 hidden sm:table-cell">${extBadge(f.extension)}</td>
        <td class="px-3 py-2.5 text-right text-xs text-surface-500 font-mono hidden md:table-cell">
          ${sizeLabel(f.size_kb)}
        </td>
        <td class="px-3 py-2.5 text-center">
          ${f.is_indexed
                ? '<span class="text-brand-400 text-xs font-mono">✓ Yes</span>'
                : '<span class="text-surface-600 text-xs font-mono">—</span>'}
        </td>
      </tr>`).join('');

        updateSelectedCount();
    } catch (e) {
        tbody.innerHTML = `<tr><td colspan="5" class="px-4 py-8 text-center text-red-400 text-sm font-mono">
      Error: ${e.message}</td></tr>`;
    }
}

function updateSelectedCount() {
    const checked = document.querySelectorAll('.file-checkbox:checked').length;
    const el = document.getElementById('selected-count');
    const btn = document.getElementById('btn-load-brain');
    if (el) el.textContent = `${checked} selected`;
    if (btn) btn.disabled = checked === 0;
}

async function loadToBrain() {
    const checked = [...document.querySelectorAll('.file-checkbox:checked')];
    const ids = checked.map(cb => parseInt(cb.dataset.id));
    if (ids.length === 0) return;

    const toast = document.getElementById('progress-toast');
    const toastMsg = document.getElementById('toast-msg');
    const toastBar = document.getElementById('toast-bar');
    toast?.classList.remove('hidden');
    if (toastMsg) toastMsg.textContent = `Indexing ${ids.length} file(s)…`;
    if (toastBar) toastBar.style.width = '30%';

    const btn = document.getElementById('btn-load-brain');
    btn.disabled = true;
    btn.innerHTML = spinnerHtml('Loading…');

    try {
        const r = await fetch('/api/index/load', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ file_ids: ids }),
        });
        const d = await r.json();
        if (toastBar) toastBar.style.width = '100%';
        if (toastMsg) toastMsg.textContent =
            `✓ Indexed ${d.stats?.indexed ?? 0} files, ${d.stats?.chunks ?? 0} chunks`;
        setTimeout(() => toast?.classList.add('hidden'), 3000);
        refreshNavStats();
        loadFiles(document.getElementById('file-search')?.value || '');
    } catch (e) {
        if (toastMsg) toastMsg.textContent = `Error: ${e.message}`;
        setTimeout(() => toast?.classList.add('hidden'), 4000);
    } finally {
        btn.disabled = false;
        btn.innerHTML = `<svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24">
      <path stroke-linecap="round" stroke-linejoin="round" d="M9.663 17h4.673M12 3v1m6.364 1.636l-.707.707M21 12h-1M4 12H3m3.343-5.657l-.707-.707m2.828 9.9a5 5 0 1 1 7.072 0l-.548.547A3.374 3.374 0 0 0 14 18.469V19a2 2 0 1 1-4 0v-.531c0-.895-.356-1.754-.988-2.386l-.548-.547z"/></svg>
      Load to Brain`;
    }
}