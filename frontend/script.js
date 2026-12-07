const API_URL = (window.APP_CONFIG && window.APP_CONFIG.API_URL) || 'http://localhost:8000';
const HISTORY_KEY = 'churn-history';
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

let schema = null;
let apiVersion = '?';

// Appel API avec nouvelles tentatives : Render gratuit s'endort, la 1re requête peut échouer
async function api(path, options = {}, retries = 0) {
  for (let attempt = 0; ; attempt++) {
    try {
      const response = await fetch(API_URL + path, options);
      const data = await response.json();
      if (!response.ok) {
        throw new Error(typeof data.detail === 'string' ? data.detail : JSON.stringify(data.detail));
      }
      return data;
    } catch (error) {
      const transient = error instanceof TypeError || error instanceof SyntaxError;
      if (!transient || attempt >= retries) throw error;
      await sleep(5000);
    }
  }
}

function setChip(id, text) {
  const el = $(id);
  el.textContent = text;
  el.classList.remove('hidden');
}

async function loadHealth() {
  const status = $('api-status');
  status.textContent = "Réveil de l'API (jusqu'à 1 min)...";
  try {
    const h = await api('/health', {}, 12);
    apiVersion = h.version;
    status.textContent = 'API connectée';
    status.className = 'chip ok';
    setChip('chip-version', 'version ' + h.version);
    setChip('chip-model', 'modèle: ' + h.modele);
    setChip('chip-f1', 'F1: ' + Number(h.f1).toFixed(3));
  } catch (error) {
    status.textContent = 'API hors ligne';
    status.className = 'chip ko';
  }
}

// Construit le formulaire à partir de la description publiée par l'API
function buildForm(fields) {
  const box = $('customer-fields');
  box.innerHTML = '';
  fields.forEach((f) => {
    const wrap = document.createElement('div');
    const label = document.createElement('label');
    label.htmlFor = f.name;
    label.textContent = f.name;
    let input;
    if (f.type === 'select') {
      input = document.createElement('select');
      input.id = f.name;
      f.options.forEach((value) => {
        const opt = document.createElement('option');
        opt.value = value;
        opt.textContent = value;
        input.appendChild(opt);
      });
      input.value = String(f.default);
    } else {
      input = document.createElement('input');
      input.type = 'number';
      input.min = f.min;
      input.max = f.max;
      input.step = f.step;
      input.value = f.default;
      input.required = true;
      input.id = f.name;
    }
    wrap.append(label, input);
    box.appendChild(wrap);
  });
}

async function loadSchema() {
  try {
    schema = await api('/schema', {}, 12);
    buildForm(schema.fields);
    $('predict-btn').disabled = false;
  } catch (error) {
    $('customer-fields').textContent = 'Impossible de charger le formulaire : ' + error.message;
  }
}

function readPayload() {
  const payload = {};
  schema.fields.forEach((f) => {
    const value = $(f.name).value;
    payload[f.name] = f.dtype === 'str' ? value : Number(value);
  });
  return payload;
}

function showResult(data) {
  const p = data.probabilite;
  const pct = (p * 100).toFixed(1);
  // niveau de risque : faible si p < 0.3, moyen si p < 0.6, sinon élevé
  const level = p < 0.3 ? ['low', 'Risque faible'] : p < 0.6 ? ['mid', 'Risque moyen'] : ['high', 'Risque élevé'];
  $('result').innerHTML = `
    <div class='verdict ${level[0]}'>${data.churn === 1 ? 'Client susceptible de partir' : 'Client susceptible de rester'}</div>
    <div class='gauge'><div class='gauge-fill ${level[0]}' style='width:${pct}%'></div></div>
    <p><strong>${pct} %</strong> de probabilité de churn &mdash; ${level[1]}</p>
    <p class='muted'>Seuil de décision de l'API : 0,5 &middot; version ${apiVersion}</p>`;
}

function loadHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY)) || [];
  } catch (e) {
    return [];
  }
}

function saveHistory(list) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(list.slice(0, 10)));
  } catch (e) {
    /* stockage indisponible */
  }
}

function renderHistory() {
  const body = document.querySelector('#history tbody');
  body.innerHTML = '';
  loadHistory().forEach((h) => {
    const tr = document.createElement('tr');
    [h.time, (h.p * 100).toFixed(1) + '%', h.churn === 1 ? 'Churn' : 'Reste', h.version].forEach((text) => {
      const td = document.createElement('td');
      td.textContent = text;
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });
}

$('prediction-form').addEventListener('submit', async (event) => {
  event.preventDefault();
  const button = $('predict-btn');
  button.disabled = true;
  button.textContent = 'Prédiction...';
  try {
    const data = await api('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(readPayload()),
    });
    showResult(data);
    const list = loadHistory();
    list.unshift({
      time: new Date().toLocaleTimeString('fr-FR'),
      p: data.probabilite,
      churn: data.churn,
      version: apiVersion,
    });
    saveHistory(list);
    renderHistory();
  } catch (error) {
    $('result').textContent = 'Erreur : ' + error.message;
  } finally {
    button.disabled = false;
    button.textContent = 'Prédire le churn';
  }
});

$('clear-history').addEventListener('click', () => {
  saveHistory([]);
  renderHistory();
});

renderHistory();
loadHealth();
loadSchema();
