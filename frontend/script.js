const imageInput = document.getElementById("imageInput");
const dropZone = document.getElementById("dropZone");
const uploadEmpty = document.getElementById("uploadEmpty");
const previewWrap = document.getElementById("previewWrap");
const imagePreview = document.getElementById("imagePreview");
const previewFilename = document.getElementById("previewFilename");
const browseButton = document.getElementById("browseButton");
const removeButton = document.getElementById("removeButton");
const generateButton = document.getElementById("generateButton");
const errorMessage = document.getElementById("errorMessage");
const resultsSection = document.getElementById("resultsSection");
const tryAnotherButton = document.getElementById("tryAnotherButton");
const systemStatus = document.getElementById("systemStatus");
const statusText = document.getElementById("statusText");

const MAX_FILE_SIZE = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
let selectedFile = null;
let previewUrl = null;

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = !message;
}

function releasePreview() {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
}

function clearSelection() {
  selectedFile = null;
  imageInput.value = "";
  releasePreview();
  imagePreview.removeAttribute("src");
  previewWrap.hidden = true;
  uploadEmpty.hidden = false;
  generateButton.disabled = true;
  resultsSection.hidden = true;
  showError("");
}

function selectFile(file) {
  showError("");
  if (!file) return;
  if (!ALLOWED_TYPES.includes(file.type)) {
    showError("Please choose a JPG, PNG or WEBP image.");
    return;
  }
  if (file.size > MAX_FILE_SIZE) {
    showError("This image is larger than 10 MB. Please choose a smaller file.");
    return;
  }

  selectedFile = file;
  releasePreview();
  previewUrl = URL.createObjectURL(file);
  imagePreview.src = previewUrl;
  previewFilename.textContent = file.name;
  uploadEmpty.hidden = true;
  previewWrap.hidden = false;
  generateButton.disabled = false;
  resultsSection.hidden = true;
}

function setLoading(isLoading) {
  generateButton.classList.toggle("loading", isLoading);
  generateButton.disabled = isLoading || !selectedFile;
  generateButton.querySelector(".button-label").textContent = isLoading
    ? "Analysing image…"
    : "Generate insights";
  generateButton.querySelector(".button-arrow").textContent = isLoading ? "⟳" : "↗";
}

browseButton.addEventListener("click", (event) => {
  event.stopPropagation();
  imageInput.click();
});

dropZone.addEventListener("click", (event) => {
  if (event.target.closest("button")) return;
  imageInput.click();
});

dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    imageInput.click();
  }
});

imageInput.addEventListener("change", () => {
  selectFile(imageInput.files?.[0]);
});

removeButton.addEventListener("click", (event) => {
  event.stopPropagation();
  clearSelection();
});

["dragenter", "dragover"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  selectFile(file);
});

generateButton.addEventListener("click", async () => {
  if (!selectedFile) return;
  showError("");
  setLoading(true);

  const formData = new FormData();
  formData.append("image", selectedFile);

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.detail || `Request failed (${response.status}).`);
    }
    if (!payload.success || !payload.resnet_prediction || !payload.generated_caption) {
      throw new Error("The server returned an incomplete prediction response.");
    }

    document.getElementById("classificationLabel").textContent =
      payload.resnet_prediction.label;
    document.getElementById("confidenceValue").textContent =
      `${Number(payload.resnet_prediction.confidence_percent).toFixed(2)}%`;
    document.getElementById("confidenceBar").style.width =
      `${Math.max(0, Math.min(100, Number(payload.resnet_prediction.confidence_percent)))}%`;
    document.getElementById("captionText").textContent = payload.generated_caption;
    document.getElementById("resultFilename").textContent = payload.filename || selectedFile.name;

    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showError(error.message || "Something went wrong while generating predictions.");
  } finally {
    setLoading(false);
  }
});

tryAnotherButton.addEventListener("click", () => {
  clearSelection();
  window.scrollTo({ top: 0, behavior: "smooth" });
});

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await response.json();
    if (!response.ok || !payload.model_loaded) throw new Error("Model not ready");
    statusText.textContent = `Model ready · ${payload.device || "local"}`;
    systemStatus.classList.remove("offline");
  } catch {
    statusText.textContent = "Model unavailable";
    systemStatus.classList.add("offline");
  }
}

checkHealth();
