"""Convert default probabilities into the PRD 0-100 risk score."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def probability_to_risk_score(probability: float) -> int:
    probability = min(max(float(probability), 0.0), 1.0)
    return int(round(probability * 100))


def risk_category(score: int) -> str:
    if score <= 33:
        return "Low"
    if score <= 66:
        return "Medium"
    return "High"


def create_scored_customers(
    applications: pd.DataFrame,
    probabilities: pd.Series,
) -> pd.DataFrame:
    scored = pd.DataFrame(
        {
            "customer_id": applications["customer_id"].to_numpy(),
            "application_id": applications["application_id"].to_numpy(),
            "default_probability": probabilities.to_numpy(),
        }
    )
    scored["risk_score"] = scored["default_probability"].map(
        probability_to_risk_score
    )
    scored["risk_category"] = scored["risk_score"].map(risk_category)
    return scored.sort_values(
        ["risk_score", "default_probability"],
        ascending=[False, False],
    )


def main() -> None:
    applications = pd.read_csv(
        ROOT / "data" / "processed" / "credora_model_dataset.csv"
    )
    model_output = ROOT / "reports" / "final_evaluation"
    probability_file = model_output / "logistic_regression_final_test_predictions.csv"

    if not probability_file.exists():
        raise FileNotFoundError(
            f"Run the modelling pipeline first. Missing: {probability_file}"
        )

    probabilities = pd.read_csv(probability_file)
    output = probabilities[["application_id", "customer_id", "default_probability"]].copy()
    output["risk_score"] = output["default_probability"].map(probability_to_risk_score)
    output["risk_category"] = output["risk_score"].map(risk_category)

    output_dir = ROOT / "data" / "scored"
    output_dir.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_dir / "scored_customers.csv", index=False)
    print(output["risk_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
