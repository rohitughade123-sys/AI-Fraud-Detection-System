document.addEventListener("DOMContentLoaded", function () {
    // Animate fraud probability meter
    document.querySelectorAll(".meter-fill").forEach(function (el) {
        const score = parseFloat(el.getAttribute("data-score"));
        if (!isNaN(score)) {
            requestAnimationFrame(function () {
                el.style.width = Math.max(0, Math.min(100, score)) + "%";
            });
        }
    });

    // Animate SHAP diverging bars
    document.querySelectorAll(".shap-bar").forEach(function (el) {
        const w = parseFloat(el.getAttribute("data-width"));
        if (!isNaN(w)) {
            requestAnimationFrame(function () {
                el.style.width = Math.max(2, Math.min(100, w)) + "%";
            });
        }
    });

    // One-click demo preset autofill on /predict
    document.querySelectorAll(".preset-btn").forEach(function (btn) {
        btn.addEventListener("click", function () {
            try {
                const data = JSON.parse(btn.getAttribute("data-preset"));
                Object.keys(data).forEach(function (key) {
                    const input = document.getElementById(key);
                    if (input) {
                        input.value = data[key];
                    }
                });
            } catch (err) {
                console.error("Failed to apply preset:", err);
            }
        });
    });
});
