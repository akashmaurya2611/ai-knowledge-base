/**
 * recorder.js — Browser MediaRecorder wrapper for voice input.
 * Captures microphone audio, sends to /api/voice/transcribe,
 * and fills the chat input with the resulting text.
 */

window._recorder = null;
window._audioChunks = [];

async function startVoiceRecording() {
    const btn = document.getElementById('btn-mic');
    const icon = document.getElementById('mic-icon');

    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        window._audioChunks = [];
        window._recorder = new MediaRecorder(stream, { mimeType: 'audio/webm' });

        window._recorder.ondataavailable = e => {
            if (e.data.size > 0) window._audioChunks.push(e.data);
        };

        window._recorder.onstop = async () => {
            // Stop all tracks to release mic
            stream.getTracks().forEach(t => t.stop());

            btn.classList.remove('recording');
            icon.innerHTML = `
        <path stroke-linecap="round" stroke-linejoin="round"
              d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/>
        <path stroke-linecap="round" stroke-linejoin="round"
              d="M19 10v2a7 7 0 0 1-14 0v-2M12 19v4M8 23h8"/>`;

            // Send to backend
            const blob = new Blob(window._audioChunks, { type: 'audio/webm' });
            const formData = new FormData();
            formData.append('audio', blob, 'recording.webm');

            btn.disabled = true;
            try {
                const r = await fetch('/api/voice/transcribe', { method: 'POST', body: formData });
                const d = await r.json();
                if (d.status === 'ok' && d.text) {
                    const chatInput = document.getElementById('chat-input');
                    if (chatInput) {
                        chatInput.value = d.text;
                        chatInput.dispatchEvent(new Event('input'));  // trigger auto-grow
                        chatInput.focus();
                    }
                } else {
                    console.warn('Transcription error:', d.error);
                }
            } catch (err) {
                console.error('Voice upload failed:', err);
            } finally {
                btn.disabled = false;
            }
        };

        window._recorder.start();
        btn.classList.add('recording');

        // Update icon to "stop" shape
        icon.innerHTML = `
      <rect x="6" y="6" width="12" height="12" rx="2"
            stroke="currentColor" stroke-width="2" fill="currentColor" opacity="0.3"/>`;

    } catch (err) {
        console.error('Microphone access denied:', err);
        alert('Microphone access denied. Please allow microphone permissions.');
    }
}

function stopVoiceRecording() {
    if (window._recorder && window._recorder.state === 'recording') {
        window._recorder.stop();
    }
}