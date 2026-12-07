/**
 * RYUKAI Mark 5.8 Study Assistant - Frontend Logic
 * Vanilla JS, no dependencies, fetches from local API
 */

const API_BASE = '/api';
const MAX_QUESTION_LEN = 500;

// DOM Elements
const messagesEl = document.getElementById('messages');
const questionInput = document.getElementById('question-input');
const chatForm = document.getElementById('chat-form');
const sendBtn = document.getElementById('send-btn');
const statusEl = document.getElementById('status');
const notesList = document.getElementById('notes-list');
const notesSearch = document.getElementById('notes-search');
const addNoteBtn = document.getElementById('add-note-btn');
const noteModal = document.getElementById('note-modal');
const noteForm = document.getElementById('note-form');
const cancelNoteBtn = document.getElementById('cancel-note');
const noteTitleInput = document.getElementById('note-title');
const noteContentInput = document.getElementById('note-content');
const noteTagsInput = document.getElementById('note-tags');

// State
let notesCache = [];
let isLoading = false;

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    checkConnection();
    loadNotes();
    setupEventListeners();
});

function setupEventListeners() {
    // Chat form
    chatForm.addEventListener('submit', handleChatSubmit);
    questionInput.addEventListener('input', () => {
        sendBtn.disabled = !questionInput.value.trim() || isLoading;
    });

    // Notes
    addNoteBtn.addEventListener('click', () => noteModal.showModal());
    cancelNoteBtn.addEventListener('click', () => noteModal.close());
    noteForm.addEventListener('submit', handleNoteSubmit);
    notesSearch.addEventListener('input', debounce(filterNotes, 150));

    // Modal close on backdrop click
    noteModal.addEventListener('click', (e) => {
        if (e.target === noteModal) noteModal.close();
    });

    // Escape key to close modal
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && noteModal.open) {
            noteModal.close();
        }
    });
}

async function checkConnection() {
    try {
        const res = await fetch(`${API_BASE}/notes`);
        if (res.ok) {
            statusEl.textContent = 'Connected';
            statusEl.classList.add('connected');
        } else {
            statusEl.textContent = 'Server error';
        }
    } catch {
        statusEl.textContent = 'Disconnected';
    }
}

async function handleChatSubmit(e) {
    e.preventDefault();
    const question = questionInput.value.trim();
    if (!question || isLoading) return;

    isLoading = true;
    sendBtn.disabled = true;
    questionInput.disabled = true;

    // Add user message
    addMessage('user', question);
    questionInput.value = '';

    try {
        const res = await fetch(`${API_BASE}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ question })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.error?.message || 'Request failed');
        }

        addMessage('assistant', data.answer, data.source, data.note_id);
    } catch (err) {
        addMessage('assistant', `Error: ${err.message}`, 'error');
    } finally {
        isLoading = false;
        sendBtn.disabled = !questionInput.value.trim();
        questionInput.disabled = false;
        questionInput.focus();
    }
}

function addMessage(role, content, source = null, noteId = null) {
    const msg = document.createElement('div');
    msg.className = `message ${role}`;

    if (role === 'user') {
        msg.innerHTML = `
            <div class="message-header">
                <span>You</span>
            </div>
            <div class="message-content">${escapeHtml(content)}</div>
        `;
    } else {
        const badgeClass = source ? `badge-${source.toLowerCase().replace(' ', '-')}` : 'badge-unknown';
        const badgeLabel = source || 'Unknown';
        msg.classList.add(source?.toLowerCase() === 'error' ? 'error' : '');

        msg.innerHTML = `
            <div class="message-header">
                <span class="source-badge ${badgeClass}">${escapeHtml(badgeLabel)}</span>
                ${noteId ? `<span class="note-ref" title="Note ID">#${noteId.slice(0, 8)}</span>` : ''}
                <span>Assistant</span>
            </div>
            <div class="message-content">${escapeHtml(content)}</div>
        `;
    }

    messagesEl.appendChild(msg);
    messagesEl.scrollTop = messagesEl.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

async function loadNotes() {
    try {
        const res = await fetch(`${API_BASE}/notes`);
        const data = await res.json();
        if (res.ok) {
            notesCache = data.notes || [];
            renderNotes(notesCache);
        }
    } catch (err) {
        console.error('Failed to load notes:', err);
    }
}

function renderNotes(notes, filterLabel = null) {
    notesList.innerHTML = '';

    if (notes.length === 0) {
        const label = filterLabel ? `No notes match "${filterLabel}".` : 'No notes yet. Click "Add Note" to create one.';
        notesList.innerHTML = `<li class="note-item empty" role="status">${escapeHtml(label)}</li>`;
        return;
    }

    notes.forEach(note => {
        const li = document.createElement('li');
        li.className = 'note-item';
        li.dataset.id = note.id;
        li.tabIndex = 0;

        const tagsHtml = note.tags && note.tags.length
            ? note.tags.map(t => `<span class="note-tag">${escapeHtml(t)}</span>`).join('')
            : '';

        li.innerHTML = `
            <div class="note-item-title">${escapeHtml(note.title)}</div>
            ${tagsHtml ? `<div class="note-item-tags">${tagsHtml}</div>` : ''}
        `;

        li.addEventListener('click', () => viewNote(note.id));
        li.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                viewNote(note.id);
            }
        });
        notesList.appendChild(li);
    });
}

function filterNotes() {
    const query = notesSearch.value.trim().toLowerCase();
    if (!query) {
        renderNotes(notesCache);
        return;
    }

    const filtered = notesCache.filter(note =>
        note.title.toLowerCase().includes(query) ||
        (note.tags || []).some(t => t.toLowerCase().includes(query))
    );
    renderNotes(filtered, query);
}

async function viewNote(noteId) {
    try {
        const res = await fetch(`${API_BASE}/notes/${encodeURIComponent(noteId)}`);
        const data = await res.json();
        if (res.ok) {
            addMessage('assistant', `**${escapeHtml(data.title)}**\n\n${escapeHtml(data.content)}`, 'Study Notes', data.id);
        }
    } catch (err) {
        console.error('Failed to load note:', err);
    }
}

async function handleNoteSubmit(e) {
    e.preventDefault();

    const title = noteTitleInput.value.trim();
    const content = noteContentInput.value.trim();
    const tags = noteTagsInput.value
        .split(',')
        .map(t => t.trim())
        .filter(t => t.length > 0);

    if (!title || !content) return;

    const saveBtn = document.getElementById('save-note');
    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving...';

    try {
        const res = await fetch(`${API_BASE}/notes`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ title, content, tags })
        });

        const data = await res.json();

        if (!res.ok) {
            throw new Error(data.error?.message || 'Failed to create note');
        }

        noteModal.close();
        noteForm.reset();
        await loadNotes();
    } catch (err) {
        alert(`Error: ${err.message}`);
    } finally {
        saveBtn.disabled = false;
        saveBtn.textContent = 'Save Note';
    }
}

function debounce(fn, delay) {
    let timeoutId;
    return (...args) => {
        clearTimeout(timeoutId);
        timeoutId = setTimeout(() => fn.apply(this, args), delay);
    };
}