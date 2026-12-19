
from pathlib import Path

import pandas as pd
from scipy.stats import (
    shapiro,
    ttest_ind,
    mannwhitneyu,
    f_oneway,
    kruskal,
    chi2_contingency,
    t,
)


BASE_DIR = Path(__file__).resolve().parent.parent


def run_statistical_tests(train_df: pd.DataFrame):
    """Run hypothesis tests using training data only."""

    required = [
        "weather",
        "delivery_time_min",
        "city",
        "payment_mode",
        "cancelled",
    ]

    missing = set(required) - set(train_df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = train_df.copy()

    df["delivery_time_min"] = pd.to_numeric(
        df["delivery_time_min"], errors="coerce"
    )

    df = df.dropna(
        subset=["weather", "delivery_time_min", "city",
                "payment_mode", "cancelled"]
    )

    results = {}

    # 1. Clear vs Rain delivery time
    clear = df.loc[
        df["weather"].str.lower() == "clear",
        "delivery_time_min"
    ]

    rain = df.loc[
        df["weather"].str.lower() == "rain",
        "delivery_time_min"
    ]

    if len(clear) < 3 or len(rain) < 3:
        raise ValueError("Insufficient clear/rain observations.")

    # Shapiro-Wilk: use reproducible samples of maximum 5000
    clear_sample = clear.sample(
        n=min(5000, len(clear)), random_state=42
    )
    rain_sample = rain.sample(
        n=min(5000, len(rain)), random_state=42
    )

    results["shapiro_clear"] = shapiro(clear_sample)
    results["shapiro_rain"] = shapiro(rain_sample)

    # Welch independent t-test
    results["welch_ttest"] = ttest_ind(
        clear, rain, equal_var=False
    )

    # Mann-Whitney U test
    results["mann_whitney"] = mannwhitneyu(
        clear, rain, alternative="two-sided"
    )

    # 2. City-wise delivery time
    city_groups = [
        group["delivery_time_min"].values
        for _, group in df.groupby("city")
        if len(group) >= 2
    ]

    if len(city_groups) < 2:
        raise ValueError("Insufficient city groups.")

    results["anova"] = f_oneway(*city_groups)
    results["kruskal_wallis"] = kruskal(*city_groups)

    # 3. Payment mode vs cancellation
    contingency = pd.crosstab(
        df["payment_mode"], df["cancelled"]
    )

    chi2, p_value, dof, expected = chi2_contingency(
        contingency
    )

    results["chi_square"] = {
        "statistic": chi2,
        "p_value": p_value,
        "degrees_of_freedom": dof,
        "observed": contingency,
        "expected": pd.DataFrame(
            expected,
            index=contingency.index,
            columns=contingency.columns,
        ),
    }

    # 4. 95% confidence interval for mean delivery time
    values = df["delivery_time_min"]
    mean = values.mean()
    standard_error = values.std(ddof=1) / (len(values) ** 0.5)

    margin = t.ppf(
        0.975, df=len(values) - 1
    ) * standard_error

    results["delivery_time_ci_95"] = {
        "mean": mean,
        "lower": mean - margin,
        "upper": mean + margin,
        "sample_size": len(values),
    }

    return results


if __name__ == "__main__":
    train_path = (
        BASE_DIR / "data" / "processed"
        / "train_orders_imputed.csv"
    )

    train = pd.read_csv(train_path)

    results = run_statistical_tests(train)

    print("\n========== NORMALITY: SHAPIRO-WILK ==========")
    print("Clear:", results["shapiro_clear"])
    print("Rain:", results["shapiro_rain"])

    print("\n========== CLEAR VS RAIN ==========")
    print("Welch t-test:", results["welch_ttest"])
    print("Mann-Whitney U:", results["mann_whitney"])

    print("\n========== CITY-WISE TESTS ==========")
    print("ANOVA:", results["anova"])
    print("Kruskal-Wallis:", results["kruskal_wallis"])

    print("\n========== CHI-SQUARE ==========")
    chi = results["chi_square"]
    print("Statistic:", chi["statistic"])
    print("P-value:", chi["p_value"])
    print("Degrees of freedom:", chi["degrees_of_freedom"])
    print("\nObserved frequencies:")
    print(chi["observed"])
    print("\nExpected frequencies:")
    print(chi["expected"].round(2))

    print("\n========== 95% CONFIDENCE INTERVAL ==========")
    print(results["delivery_time_ci_95"])
