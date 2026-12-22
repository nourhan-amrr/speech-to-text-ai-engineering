"use strict";

const $ = (id) => document.getElementById(id);
let engines = [];
let maxUploadMb = 25;

function showStatus(message, isError = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", isError);
}

function updatePrivacy() {
  const engine = engines.find((e) => e.name === $("engine").value);
  $("privacy").hidden = !engine || engine.local;
}

async function loadOptions() {
  const response = await fetch("/api/options");
  if (!response.ok) throw new Error("options");
  const data = await response.json();
  engines = data.engines;
  maxUploadMb = data.max_upload_mb;
  for (const engine of engines) {
    const label = engine.installed ? `${engine.label} (${engine.model})` : `${engine.label} (not installed)`;
    const option = new Option(label, engine.name);
    option.disabled = !engine.installed;
    $("engine").add(option);
  }
  const preferred = engines.find((e) => e.name === data.default_engine && e.installed) || engines.find((e) => e.installed);
  if (preferred) $("engine").value = preferred.name;
  for (const name of data.preprocessing) $("preprocessing").add(new Option(name.replaceAll("_", " + "), name));
  $("preprocessing").value = data.default_preprocessing;
  $("language").value = data.default_language;
  $("file").accept = data.extensions.join(",");
  $("limits").textContent = `(${data.extensions.join(" ")}, up to ${maxUploadMb} MB)`;
  updatePrivacy();
}

function showResult(data) {
  $("text").textContent = data.text || "(no speech recognised)";
  const percent = (v) => `${(v * 100).toFixed(2)}%`;
  const rows = [
    ["Audio", `${data.audio_seconds.toFixed(2)} s`],
    ["Inference", `${data.inference_seconds.toFixed(2)} s`],
    ["Real-Time Factor", data.rtf.toFixed(3)],
    ["Model", data.model],
  ];
  if (data.wer !== null) rows.push(["WER", percent(data.wer)], ["CER", percent(data.cer)]);
  $("metrics").replaceChildren(...rows.map(([name, value]) => {
    const box = document.createElement("div");
    const dt = document.createElement("dt");
    const dd = document.createElement("dd");
    dt.textContent = name;
    dd.textContent = value;
    box.append(dt, dd);
    return box;
  }));
  $("result").hidden = false;
}

$("engine").addEventListener("change", updatePrivacy);

$("file").addEventListener("change", () => {
  const file = $("file").files[0];
  if ($("player").src) URL.revokeObjectURL($("player").src);
  $("player").hidden = !file;
  if (file) $("player").src = URL.createObjectURL(file);
});

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = $("file").files[0];
  if (file && file.size > maxUploadMb * 1024 * 1024) return showStatus(`File exceeds ${maxUploadMb} MB.`, true);
  const body = new FormData($("form"));
  $("submit").disabled = true;
  $("result").hidden = true;
  showStatus("Transcribing... the first run of a model also downloads it.");
  try {
    const response = await fetch("/api/transcribe", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || "Request failed.");
    showResult(data);
    showStatus("Done.");
  } catch (error) {
    showStatus(error instanceof TypeError ? "Could not reach the server." : error.message, true);
  } finally {
    $("submit").disabled = false;
  }
});

$("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText($("text").textContent);
    showStatus("Copied.");
  } catch {
    showStatus("Copy failed. Select the text manually.", true);
  }
});

loadOptions().catch(() => showStatus("Could not load options. Is the server running?", true));
