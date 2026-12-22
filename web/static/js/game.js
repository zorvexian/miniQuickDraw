const canvas = document.getElementById("canvas");

const ctx = canvas.getContext("2d");

const clearBtn = document.getElementById("clearBtn");

const guessBtn = document.getElementById("guessBtn");

const predictionText = document.getElementById("prediction");

const confidenceText = document.getElementById("confidence");

const messageText = document.getElementById("message");

const scoreText = document.getElementById("score");

const targetText = document.getElementById("target");


const classes = [
    "apple",
    "banana",
    "car",
    "cat",
    "dog",
    "house",
    "tree",
    "fish",
    "star",
    "circle",
    "clock",
    "bicycle",
    "flower",
    "sun",
    "airplane"
];


let target = "";
let score = 0;

let drawing = false;
let hasDrawn = false;


// Initialize canvas
function clearCanvas() {

    ctx.fillStyle = "white";

    ctx.fillRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

}

clearCanvas();

ctx.strokeStyle = "black";

ctx.lineWidth = 12;

ctx.lineCap = "round";

ctx.lineJoin = "round";


// Random target
function newRound() {

    target = classes[
        Math.floor(Math.random() * classes.length)
    ];

    targetText.textContent = "Target: " + target;

    clearCanvas();

    predictionText.textContent = "AI Prediction: -";

    confidenceText.textContent = "Confidence: -";

    messageText.textContent = "";

    hasDrawn = false;

}


// Drawing functionality
function getPosition(event) {

    const rect = canvas.getBoundingClientRect();

    return {

        x: (event.clientX - rect.left) *
           canvas.width / rect.width,

        y: (event.clientY - rect.top) *
           canvas.height / rect.height

    };

}


canvas.addEventListener("pointerdown", (event) => {

    drawing = true;

    hasDrawn = true;

    const pos = getPosition(event);

    ctx.beginPath();

    ctx.moveTo(pos.x, pos.y);

});


canvas.addEventListener("pointermove", (event) => {

    if (!drawing) return;

    const pos = getPosition(event);

    ctx.lineTo(pos.x, pos.y);

    ctx.stroke();

});


canvas.addEventListener("pointerup", () => {

    drawing = false;

});


canvas.addEventListener("pointerleave", () => {

    drawing = false;

});


clearBtn.addEventListener("click", () => {

    clearCanvas();

    hasDrawn = false;

    messageText.textContent = "";

});


// Send drawing to AI
guessBtn.addEventListener("click", async () => {

    if (!hasDrawn) {

        messageText.textContent = "Draw something first!";

        return;

    }

    const image = canvas.toDataURL("image/png");

    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                image: image
            })

        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Prediction failed");
        }

        const prediction = result.prediction;

        predictionText.textContent =
            "AI Prediction: " + prediction;

        confidenceText.textContent =
            "Confidence: " + result.confidence + "%";


        // Check answer
        if (prediction === target) {

            score++;

            scoreText.textContent = "Score: " + score;

            messageText.textContent = "Correct! +1 Point";

            setTimeout(newRound, 1500);

        } else {

            messageText.textContent =
                "Not quite! Try again.";

        }

    } catch (error) {

        messageText.textContent =
            "Error: " + error.message;

    }

});


// Start game
newRound();
