from IPython.display import display
import json
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# 1. Налаштування та завантаження даних
# ============================================================

DATASET_PATH = r"D:\Desktop\Computational Social Science\Project\Week_1\data\reddit_ukraine_support_processed.csv"

GOLD_PATH = r"D:\Desktop\Computational Social Science\Project\war_discourse\Data_parsing\data\reactions\gold_sample.csv"

CLASSES = ["negative", "neutral", "positive"]

LABEL_MAPPING = {
    -1: "negative",
     0: "neutral",
     1: "positive"
}

gold = pd.read_csv(GOLD_PATH, dtype=str)

# Залишаємо тільки приклади з ручними оцінками
gold = gold[
    gold["label"].notna() &
    (gold["label"].str.strip() != "")
].copy()

# Відновлюємо ID коментаря з pair_id
gold["comment_id"] = (
    gold["pair_id"].str.rsplit("_", n=1).str[0]
)

print("Розмічених пар:", len(gold))


# ============================================================
# 2. Завантаження прогнозів із великого датасету
# ============================================================

needed_ids = set(gold["comment_id"])

found = []

# Читаємо великий датасет частинами, щоб не завантажувати
# весь файл у пам'ять
for chunk in pd.read_csv(
    DATASET_PATH,
    usecols=["id", "reaction"],
    dtype={"id": str},
    chunksize=200_000
):
    matches = chunk[chunk["id"].isin(needed_ids)]

    if not matches.empty:
        found.append(matches)

if found:
    dataset_matches = pd.concat(found, ignore_index=True)
else:
    raise ValueError("Не знайдено жодного коментаря з gold_sample.")

# Якщо ID повторюються, залишаємо перший запис
dataset_unique = dataset_matches.drop_duplicates(
    "id",
    keep="first"
)


# ============================================================
# 3. Зіставлення ручних оцінок із прогнозами моделі
# ============================================================

check = gold.merge(
    dataset_unique,
    left_on="comment_id",
    right_on="id",
    how="left"
)


def extract_prediction(row):
    """Отримує прогноз саме для країни, зазначеної в target."""

    try:
        reactions = json.loads(row["reaction"])

        if not isinstance(reactions, dict):
            return np.nan

        return reactions.get(row["target"], np.nan)

    except (ValueError, TypeError):
        return np.nan


check["prediction"] = check.apply(
    extract_prediction,
    axis=1
)

# Статистика зіставлення
total = len(check)
comment_found = check["id"].notna().sum()
prediction_found = check["prediction"].notna().sum()

print("\n========== MATCHING STATISTICS ==========")
print("Усього розмічених пар:", total)
print("Коментар знайдено:", comment_found)
print("Коментар не знайдено:", total - comment_found)
print("Знайдено прогноз для потрібної країни:", prediction_found)
print(
    "Коментар знайдено, але прогнозу країни немає:",
    comment_found - prediction_found
)


# ============================================================
# 4. Підготовка даних для оцінювання
# ============================================================

evaluation = check[
    check["prediction"].notna()
].copy()

# Справжні мітки
evaluation["true_label"] = (
    evaluation["label"].str.strip().str.lower()
)

# Прогнози моделі: -1, 0, 1 -> назви класів
evaluation["predicted_label"] = (
    pd.to_numeric(evaluation["prediction"], errors="coerce")
    .map(LABEL_MAPPING)
)

# Залишаємо тільки коректні мітки
evaluation = evaluation[
    evaluation["true_label"].isin(CLASSES) &
    evaluation["predicted_label"].isin(CLASSES)
].copy()

print("\nПрикладів для оцінювання:", len(evaluation))


# ============================================================
# 5. Загальні метрики моделі
# ============================================================

print("\n========== OVERALL EVALUATION ==========")

print("\nAccuracy:")
print(f"{accuracy_score(evaluation['true_label'], evaluation['predicted_label']):.3f}")

print("\nClassification report:")
print(classification_report(
    evaluation["true_label"],
    evaluation["predicted_label"],
    labels=CLASSES,
    digits=3,
    zero_division=0
))

print("\nConfusion matrix:")
cm = confusion_matrix(
    evaluation["true_label"],
    evaluation["predicted_label"],
    labels=CLASSES
)

cm_df = pd.DataFrame(
    cm,
    index=[f"Actual {c}" for c in CLASSES],
    columns=[f"Predicted {c}" for c in CLASSES]
)

display(cm_df)


# ============================================================
# 6. Метрики окремо для України, Росії та інших країн
# ============================================================

groups = {
    "Ukraine": ["Ukraine"],
    "Russia": ["Russia"],
    "Other countries": [
        country
        for country in evaluation["target"].unique()
        if country not in ["Ukraine", "Russia"]
    ]
}

for group_name, targets in groups.items():

    subset = evaluation[
        evaluation["target"].isin(targets)
    ]

    print(f"\n{'=' * 55}")
    print(f"{group_name} — {len(subset)} examples")
    print("=" * 55)

    if subset.empty:
        print("Немає прикладів для оцінювання.")
        continue

    print(
        "Accuracy:",
        f"{accuracy_score(subset['true_label'], subset['predicted_label']):.3f}"
    )

    print("\nClassification report:")
    print(classification_report(
        subset["true_label"],
        subset["predicted_label"],
        labels=CLASSES,
        digits=3,
        zero_division=0
    ))

    print("Confusion matrix:")

    group_cm = confusion_matrix(
        subset["true_label"],
        subset["predicted_label"],
        labels=CLASSES
    )

    display(pd.DataFrame(
        group_cm,
        index=[f"Actual {c}" for c in CLASSES],
        columns=[f"Predicted {c}" for c in CLASSES]
    ))

# The model achieved an **accuracy of 75.4%** on the evaluated sample of 195 pairs. Its **macro F1-score was 0.701**, while the weighted F1-score reached 0.746, indicating a reasonably good overall agreement with human annotations.

#Performance varied across sentiment classes. The model performed best when identifying **neutral sentiment**, with an F1-score of 0.800 and a recall of 0.865. It was less effective at detecting positive sentiment: although its precision was 0.765, its recall was only 0.464, meaning that it missed more than half of the genuinely positive cases. Negative sentiment was identified with an F1-score of 0.724.

#Overall, these results suggest that the model provides a useful approximation of sentiment towards individual countries, particularly for neutral and negative statements. However, positive sentiment is more difficult for the model to detect, and the resulting trends should therefore be interpreted with this limitation in mind.

#Although the gold sample contained 389 hand-labelled pairs, predictions for the corresponding country were available for only 195 of them. Therefore, the reported metrics are calculated on this subset rather than the entire gold sample.