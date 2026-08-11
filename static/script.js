document.addEventListener("DOMContentLoaded", function () {

    // =========================
    // FRAUD RISK METER
    // =========================

    const riskFill = document.querySelector(".risk-fill");

    if (riskFill) {

        const score = parseFloat(
            riskFill.getAttribute("data-score")
        );

        if (!isNaN(score)) {

            setTimeout(function () {

                riskFill.style.width = score + "%";

            }, 100);

        }

    }


    // =========================
    // FORM TIME UNIT HANDLING
    // =========================

    const timeUnit = document.getElementById("time_unit");
    const timeValue = document.getElementById("time_value");

    if (timeUnit && timeValue) {

        timeUnit.addEventListener("change", function () {

            const unit = timeUnit.value;

            if (unit === "seconds") {

                timeValue.placeholder =
                    "Enter seconds";

            }

            else if (unit === "minutes") {

                timeValue.placeholder =
                    "Enter minutes";

            }

            else if (unit === "hours") {

                timeValue.placeholder =
                    "Enter hours";

            }

            else if (unit === "days") {

                timeValue.placeholder =
                    "Enter days";

            }

            else if (unit === "months") {

                timeValue.placeholder =
                    "Enter months";

            }

        });

    }

});