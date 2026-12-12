const fileInput = document.getElementById("fileInput");
const preview = document.getElementById("preview");
const predictButton = document.getElementById("predictButton");
const spinner = document.getElementById("spinner");
const errorMessage = document.getElementById("error");

function showError(message) {
  errorMessage.textContent = message;
  errorMessage.hidden = false;
}

function clearError() {
  errorMessage.textContent = "";
  errorMessage.hidden = true;
}

fileInput.addEventListener("change", function () {
  clearError();
  const file = this.files[0];
  if (file) {
    preview.src = URL.createObjectURL(file);
    preview.alt = "Selected image preview";
    preview.hidden = false;
  }
});

async function predict() {
  clearError();
  const file = fileInput.files[0];
  if (!file) {
    showError("Upload a JPEG or PNG image first.");
    return;
  }

  spinner.style.display = "block";
  predictButton.disabled = true;
  try {
    const formData = new FormData();
    formData.append("image", file);
    const response = await fetch("/predict", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction could not be completed.");
    }

    document.getElementById("prediction").textContent = `Prediction: ${data.prediction}`;
    document.getElementById("confidenceText").textContent = `${data.confidence}% confidence`;
    document.getElementById("confidenceBar").style.width = `${data.confidence}%`;
    document.getElementById("heatmap").src = `data:image/jpeg;base64,${data.heatmap}`;
    document.getElementById("resultCard").style.display = "block";
  } catch (error) {
    showError(error.message || "Prediction could not be completed.");
  } finally {
    spinner.style.display = "none";
    predictButton.disabled = false;
  }
}

predictButton.addEventListener("click", predict);
