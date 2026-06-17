const form = document.querySelector("#chatForm");
const input = document.querySelector("#messageInput");
const messages = document.querySelector("#messages");
const statusLine = document.querySelector("#status");
const micButton = document.querySelector("#micButton");
const autoSpeak = document.querySelector("#autoSpeak");
const clearButton = document.querySelector("#clearButton");
const segments = Array.from(document.querySelectorAll(".segment"));

let direction = "auto";
let recognition = null;
let listening = false;
let history = [];

function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function targetLang(resultDirection) {
  return resultDirection === "kpele_to_fr" ? "fr-FR" : "fr-FR";
}

function kpelePronunciationText(text) {
  const replacements = new Map([
    ["ɓ", "b"],
    ["Ɓ", "B"],
    ["ɛ", "è"],
    ["Ɛ", "È"],
    ["ɔ", "o"],
    ["Ɔ", "O"],
    ["ɠ", "g"],
    ["Ɠ", "G"],
    ["ɣ", "gh"],
    ["Ɣ", "Gh"],
    ["ŋ", "ng"],
    ["Ŋ", "Ng"],
    ["ɲ", "gn"],
    ["Ɲ", "Gn"],
    ["↓", ""],
  ]);
  let output = String(text || "");
  replacements.forEach((value, key) => {
    output = output.replaceAll(key, value);
  });
  output = output
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[;]/g, ". ")
    .replace(/[«»"()]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  return output || text;
}

function speakWithBrowser(text, lang = "fr-FR", rate = 0.95) {
  if (!("speechSynthesis" in window) || !text) return false;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = lang;
  utterance.rate = rate;
  window.speechSynthesis.speak(utterance);
  return true;
}

function speak(text, resultDirection = direction, result = null) {
  if (!text) return;
  if (resultDirection === "fr_to_kpele") {
    const spokenText = result?.spoken_answer || kpelePronunciationText(text);
    if (speakWithBrowser(spokenText, "fr-FR", 0.78)) {
      statusLine.textContent = "Lecture vocale pkele approximative";
      return;
    }
    statusLine.textContent = "Lecture vocale indisponible";
    return;
  }
  if (speakWithBrowser(text, targetLang(resultDirection), 0.95)) {
    statusLine.textContent = "Lecture vocale francaise";
  }
}

function addMessage(role, text, result = null) {
  const item = document.createElement("article");
  item.className = `message ${role}`;
  const safeText = escapeHtml(text);
  let meta = "";
  let alternatives = "";
  let note = "";
  let sources = "";
  let suggestions = "";

  if (role === "assistant" && result) {
    const confidence = Math.round((result.confidence || 0) * 100);
    meta = `
      <div class="meta">
        <strong>${escapeHtml(result.target_language || "")}</strong>
        <span>${confidence}%</span>
        <button class="listen-button" type="button">Ecouter</button>
      </div>
    `;
    if (Array.isArray(result.alternatives) && result.alternatives.length) {
      const rows = result.alternatives
        .slice(0, 3)
        .map((alt) => `<li>${escapeHtml(alt.answer)} <span>(${Math.round(alt.score * 100)}%)</span></li>`)
        .join("");
      alternatives = `<ol class="alternatives">${rows}</ol>`;
    }
    if (result.note) {
      note = `<p class="note">${escapeHtml(result.note)}</p>`;
    }
    if (Array.isArray(result.sources) && result.sources.length) {
      const rows = result.sources
        .slice(0, 3)
        .map((source) => `${escapeHtml(source.source_file || "dictionnaire")} p.${escapeHtml(String(source.source_page || ""))}`)
        .join(" · ");
      sources = `<p class="sources">${rows}</p>`;
    }
    if (Array.isArray(result.suggestions) && result.suggestions.length) {
      const chips = result.suggestions
        .slice(0, 4)
        .map((value) => `<button class="suggestion" type="button">${escapeHtml(value)}</button>`)
        .join("");
      suggestions = `<div class="suggestions">${chips}</div>`;
    }
  }

  item.innerHTML = `<div class="bubble">${safeText}</div>${meta}${note}${sources}${alternatives}${suggestions}`;
  const listenButton = item.querySelector(".listen-button");
  if (listenButton) {
    listenButton.addEventListener("click", () => speak(text, result.direction, result));
  }
  item.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => sendMessage(button.textContent.trim()));
  });
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
}

async function sendMessage(message) {
  addMessage("user", message);
  history.push({ role: "user", content: message, direction });
  input.value = "";
  statusLine.textContent = "Je reflechis...";
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, direction, history: history.slice(-12) }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Erreur API");
    addMessage("assistant", result.answer, result);
    history.push({
      role: "assistant",
      content: result.answer,
      direction: result.direction,
      status: result.status,
    });
    statusLine.textContent = result.status === "not_found" ? "A completer avec plus de donnees" : "Reponse prete";
    if (autoSpeak.checked) speak(result.answer, result.direction, result);
  } catch (error) {
    statusLine.textContent = "Erreur";
    addMessage("assistant", error.message);
  }
}

segments.forEach((button) => {
  button.addEventListener("click", () => {
    direction = button.dataset.direction;
    segments.forEach((segment) => segment.classList.toggle("active", segment === button));
    input.focus();
  });
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (message) sendMessage(message);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

function setupRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRecognition) {
    micButton.disabled = true;
    micButton.title = "Micro indisponible";
    return;
  }
  recognition = new SpeechRecognition();
  recognition.continuous = false;
  recognition.interimResults = true;
  recognition.lang = "fr-FR";

  recognition.onstart = () => {
    listening = true;
    micButton.classList.add("listening");
    statusLine.textContent = "Ecoute...";
  };
  recognition.onend = () => {
    listening = false;
    micButton.classList.remove("listening");
    statusLine.textContent = "Pret";
  };
  recognition.onerror = () => {
    listening = false;
    micButton.classList.remove("listening");
    statusLine.textContent = "Micro indisponible";
  };
  recognition.onresult = (event) => {
    let transcript = "";
    for (let index = event.resultIndex; index < event.results.length; index += 1) {
      transcript += event.results[index][0].transcript;
    }
    input.value = transcript.trim();
    if (event.results[event.results.length - 1].isFinal && input.value.trim()) {
      sendMessage(input.value.trim());
    }
  };
}

micButton.addEventListener("click", () => {
  if (!recognition) return;
  if (listening) {
    recognition.stop();
  } else {
    if (direction === "kpele_to_fr") {
      statusLine.textContent = "Micro pkele experimental: le texte reste plus fiable";
    }
    recognition.start();
  }
});

clearButton.addEventListener("click", () => {
  history = [];
  messages.innerHTML = "";
  input.value = "";
  statusLine.textContent = "Nouvelle discussion";
  input.focus();
});

async function healthCheck() {
  try {
    const response = await fetch("/api/health");
    const result = await response.json();
    statusLine.textContent = result.ok ? "Modele local charge" : "Modele absent";
  } catch {
    statusLine.textContent = "API indisponible";
  }
}

setupRecognition();
healthCheck();
