// ==========================================================
// ELEMENTS
// ==========================================================

const form = document.getElementById("predictionForm");

const loading = document.getElementById("loading");

const resultCard = document.getElementById("resultCard");

const probability = document.getElementById("probability");

const prediction = document.getElementById("prediction");

const threshold = document.getElementById("threshold");

// ==========================================================
// FORM SUBMIT
// ==========================================================

form.addEventListener("submit", async function (e) {

    e.preventDefault();

    resultCard.style.display = "none";

    loading.style.display = "block";

    const formData = new FormData(form);

    try {

        const response = await fetch("/predict", {

            method: "POST",

            body: formData

        });

        const result = await response.json();

        loading.style.display = "none";

        resultCard.style.display = "block";

        probability.innerHTML =
            (result.purchase_probability * 100).toFixed(2) + "%";

        threshold.innerHTML =
            (result.threshold * 100).toFixed(2) + "%";

        prediction.innerHTML = result.message;

        if (result.prediction === 1) {

            prediction.style.background = "#16a34a";

        }
        else {

            prediction.style.background = "#dc2626";

        }

    }

    catch (error) {

        loading.style.display = "none";

        alert("Prediction Failed.");

        console.error(error);

    }

});