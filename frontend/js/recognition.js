(function () {
  "use strict";

  const MAX_BYTES = 5 * 1024 * 1024;
  const definitions = {
    digits: {
      prediction: (result) => result.predicted_digit,
      confidence: (result) => result.confidence_score,
      label: "Predicted digit",
      details: (result) => []
    },
    characters: {
      prediction: (result) => result.predicted_character,
      confidence: (result) => result.confidence_score,
      label: "Predicted character",
      details: (result) => []
    },
    signatures: {
      prediction: (result) => result.prediction,
      confidence: (result) => result.confidence_score,
      label: "Verification result",
      details: (result) => [{ label: "Raw probability", value: result.raw_probability }]
    },
    handwriting: {
      prediction: (result) => result.transcription,
      confidence: () => null,
      label: "Transcription",
      details: (result) => [
        { label: "Characters", value: result.character_count },
        { label: "Preprocessing", value: result.preprocessing_status },
        { label: "Accuracy status", value: result.accuracy_status }
      ]
    }
  };

  function formatConfidence(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return null;
    return (value * 100).toFixed(1) + "%";
  }

  function makeMetric(label, value) {
    const wrapper = document.createElement("div");
    wrapper.className = "result-metric";
    const name = document.createElement("div");
    name.className = "result-metric-label";
    name.textContent = label;
    const content = document.createElement("div");
    content.className = "result-metric-value";
    content.textContent = value == null || value === "" ? "Not provided" : String(value);
    wrapper.append(name, content);
    return wrapper;
  }

  function setupWorkspace(form) {
    const moduleName = form.dataset.module;
    const endpoint = form.dataset.endpoint;
    const definition = definitions[moduleName];
    const fileInput = form.querySelector("input[type=file]");
    const dropzone = form.querySelector("[data-dropzone]");
    const preview = form.querySelector("[data-preview]");
    const fileName = form.querySelector("[data-file-name]");
    const fileSize = form.querySelector("[data-file-size]");
    const removeButton = form.querySelector("[data-remove-file]");
    const submitButton = form.querySelector("[data-submit]");
    const loading = form.querySelector("[data-loading]");
    const errorBox = form.querySelector("[data-error]");
    const placeholder = document.querySelector("[data-result-placeholder]");
    const resultContent = document.querySelector("[data-result-content]");
    const resultLabel = document.querySelector("[data-result-label]");
    const resultValue = document.querySelector("[data-result-value]");
    const resultMetrics = document.querySelector("[data-result-metrics]");
    const resultNote = document.querySelector("[data-result-note]");
    let selectedFile = null;
    let previewUrl = null;

    function showError(message) {
      errorBox.textContent = message;
      errorBox.style.display = "block";
    }

    function clearError() {
      errorBox.textContent = "";
      errorBox.style.display = "none";
    }

    function clearResult() {
      placeholder.hidden = false;
      resultContent.style.display = "none";
      resultMetrics.replaceChildren();
    }

    function setFile(file) {
      clearError();
      if (!file) return;
      if (!/^image\/(png|jpeg)$/.test(file.type)) {
        showError("Choose a PNG or JPEG image.");
        return;
      }
      if (file.size > MAX_BYTES) {
        showError("The image is larger than the 5 MB upload limit.");
        return;
      }
      selectedFile = file;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(file);
      preview.src = previewUrl;
      preview.alt = "Preview of " + file.name;
      fileName.textContent = file.name;
      fileSize.textContent = (file.size / 1024).toFixed(1) + " KB";
      dropzone.classList.add("has-file");
      submitButton.disabled = false;
      clearResult();
    }

    function removeFile() {
      selectedFile = null;
      fileInput.value = "";
      preview.removeAttribute("src");
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = null;
      dropzone.classList.remove("has-file");
      submitButton.disabled = true;
      clearError();
      clearResult();
    }

    function renderResult(payload) {
      if (!payload || payload.status !== "success" || !payload.result) {
        throw new Error("The API returned an unexpected response.");
      }
      const result = payload.result;
      const prediction = definition.prediction(result);
      if (prediction == null) throw new Error("The API response did not contain a prediction.");
      resultLabel.textContent = definition.label;
      resultValue.textContent = String(prediction) === "" ? "No text recognized" : String(prediction);
      resultMetrics.replaceChildren();
      const confidence = definition.confidence(result);
      resultMetrics.appendChild(makeMetric("Confidence", formatConfidence(confidence) || "Not returned by API"));
      definition.details(result).forEach((detail) => {
        if (detail.value !== undefined) resultMetrics.appendChild(makeMetric(detail.label, detail.value));
      });
      resultNote.textContent = payload.notice || "Prediction returned by the SignGuard AI API.";
      placeholder.hidden = true;
      resultContent.style.display = "block";
      window.SignGuard.addHistory({
        module: moduleName,
        moduleLabel: form.dataset.moduleLabel,
        prediction: String(prediction),
        confidence: typeof confidence === "number" ? confidence : null,
        fileName: selectedFile ? selectedFile.name : "Image upload",
        createdAt: new Date().toISOString()
      });
    }

    fileInput.addEventListener("change", () => setFile(fileInput.files && fileInput.files[0]));
    dropzone.addEventListener("dragover", (event) => {
      event.preventDefault();
      dropzone.classList.add("dragover");
    });
    ["dragleave", "dragend"].forEach((eventName) => dropzone.addEventListener(eventName, () => dropzone.classList.remove("dragover")));
    dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      dropzone.classList.remove("dragover");
      setFile(event.dataTransfer.files && event.dataTransfer.files[0]);
    });
    dropzone.addEventListener("click", (event) => {
      if (event.target.closest("button")) return;
      fileInput.click();
    });
    dropzone.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
      }
    });
    removeButton.addEventListener("click", removeFile);
    const browseButton = form.querySelector("[data-browse]");
    if (browseButton) browseButton.addEventListener("click", () => fileInput.click());
    submitButton.addEventListener("click", async () => {
      clearError();
      if (!selectedFile) {
        showError("Choose an image before submitting.");
        return;
      }
      submitButton.disabled = true;
      loading.classList.add("visible");
      loading.setAttribute("aria-hidden", "false");
      try {
        const data = new FormData();
        data.append("file", selectedFile);
        const response = await fetch(window.SignGuard.API_BASE + endpoint, { method: "POST", body: data });
        let payload;
        try { payload = await response.json(); }
        catch (_) { throw new Error("The backend returned an unreadable response."); }
        if (!response.ok) {
          const detail = payload && payload.detail;
          throw new Error(typeof detail === "string" ? detail : "Request failed with HTTP " + response.status + ".");
        }
        renderResult(payload);
      } catch (error) {
        showError(error instanceof TypeError ? "Could not reach the backend. Confirm it is running at " + window.SignGuard.API_BASE + "." : error.message || "Recognition failed. Please try again.");
      } finally {
        loading.classList.remove("visible");
        loading.setAttribute("aria-hidden", "true");
        submitButton.disabled = !selectedFile;
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    document.querySelectorAll(".recognition-form").forEach(setupWorkspace);
  });
})();
