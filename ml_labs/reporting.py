"""Таблицы, графики и выводы лабораторных работ."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics

from .experiments import VARIANTS


def audit(data):
    rows = []
    for split, X, y in [("train", data.X_train, data.y_train),
                        ("test", data.X_test, data.y_test)]:
        rows.append({"Часть": split, "Объектов": len(X), "Признаков": X.shape[1],
                     "Пропуски X + y": int(X.isna().sum().sum() + np.isnan(y).sum()),
                     "Повторные строки X": int(X.duplicated().sum()),
                     "Среднее y": y.mean(), "Доля y=0": (y == 0).mean(),
                     "Медиана y": np.median(y), "95-й перцентиль y": np.quantile(y, 0.95),
                     "Максимум y": y.max()})
    return pd.DataFrame(rows)


def explore(heart, blog):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), layout="constrained")
    heart_counts = np.bincount(heart.y_train)
    axes[0].bar(["0 — выжил", "1 — смерть"], heart_counts, color=["#4279af", "#c46c48"])
    axes[0].set(title="Heart Failure · классы train", ylabel="Количество пациентов")
    axes[1].hist(np.log1p(blog.y_train), bins=30, color="#4279af")
    axes[1].set(title="BlogFeedback · цель train", xlabel="log(1 + комментарии)", ylabel="Записи")
    axes[2].boxplot([heart.X_train.loc[heart.y_train == label, "serum_creatinine"]
                     for label in (0, 1)], tick_labels=["0", "1"])
    axes[2].set(title="Креатинин по классу · train", xlabel="DEATH_EVENT", ylabel="мг/дл")
    plt.show()


def diagnostics(data, predictions):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    if data.classification:
        for index, (name, (_, score)) in enumerate(predictions.items()):
            false_positive, true_positive, _ = metrics.roc_curve(data.y_test, score)
            axes[0].plot(false_positive, true_positive, label=name, linestyle=["-", "--", "-.", ":"][index])
        axes[0].plot([0, 1], [0, 1], color="grey", linestyle=":")
        axes[0].set(title="ROC на test", xlabel="FPR", ylabel="TPR")
        axes[0].legend(fontsize=8, loc="lower right")
        pred, _ = predictions[VARIANTS[1]]
        matrix = metrics.confusion_matrix(data.y_test, pred, labels=[0, 1])
        metrics.ConfusionMatrixDisplay(matrix, display_labels=[0, 1]).plot(ax=axes[1], colorbar=False)
        axes[1].set(title=VARIANTS[1], xlabel="Прогноз", ylabel="Фактический класс")
    else:
        pred, _ = predictions[VARIANTS[1]]
        x, y = np.log1p(data.y_test), np.log1p(pred)
        maximum = max(x.max(), y.max())
        axes[0].scatter(x, y, s=8, alpha=0.25, color="#4279af")
        axes[0].plot([0, maximum], [0, maximum], color="grey", linestyle=":")
        axes[0].set(title=VARIANTS[1], xlabel="log(1 + факт)", ylabel="log(1 + прогноз)")
        day = pd.Series(np.abs(data.y_test - pred)).groupby(data.test_dates).mean()
        axes[1].plot(np.arange(len(day)), day, color="#c46c48")
        tick_indices = np.arange(0, len(day), 12)
        axes[1].set_xticks(tick_indices, [date[5:10] for date in day.index[tick_indices]], rotation=30)
        axes[1].set(title="MAE по датам test", xlabel="Дата среза (месяц.день)", ylabel="Комментарии")
    plt.show()


def conclusions(data, cv, result):
    from IPython.display import Markdown, display

    key = "ROC-AUC" if data.classification else "MAE"
    delta = "рост" if data.classification else "снижение"
    base, tuned, own, own_tuned = result[key]
    cv_key = f"CV {key}"
    cv_base = cv.iloc[0][cv_key]
    selected = result.iloc[1]["Гипотеза"]
    cv_tuned = cv.loc[cv["Гипотеза"] == selected, cv_key].iloc[0]
    direction = 1 if data.classification else -1
    takeaway = ["ухудшилось", "совпало", "улучшилось"][int(np.sign(direction * (tuned - base))) + 1]
    units = "ед. ROC-AUC" if data.classification else "комментария"
    text = [
        f"### {data.name}",
        f"- Среди модификаций по CV выбрана «{selected}». CV {key} "
        f"базы {cv_base:.4f}, выбранной модификации {cv_tuned:.4f}. "
        f"{'Выбранный вариант превосходит базу на CV.' if direction * (cv_tuned - cv_base) > 0 else 'Базовый вариант на CV показал равный или лучший результат.'}",
        f"- На test значение {key} у sklearn изменилось с {base:.4f} до {tuned:.4f}. "
        f"Качество {takeaway} по основной метрике ({delta} означает улучшение).",
        f"- Базовый NumPy относительно базового sklearn: {key} {own:.4f} против {base:.4f}, "
        f"разность {own - base:+.4f} {units}.",
        f"- NumPy с модификацией: {key} {own_tuned:.4f}, разность с улучшенным sklearn "
        f"{own_tuned - tuned:+.4f} {units}, разность с базовым NumPy {own_tuned - own:+.4f} {units}.",
    ]
    if data.classification:
        text.append(f"- При пороге 0,5 recall sklearn изменился с {result.iloc[0]['Recall']:.3f} "
                    f"до {result.iloc[1]['Recall']:.3f}. ROC-AUC оценивает порядок объектов независимо от порога.")
    else:
        text.append(f"- RMSE sklearn изменилась с {result.iloc[0]['RMSE']:.3f} до "
                    f"{result.iloc[1]['RMSE']:.3f}. Эта метрика сильнее реагирует на крупные ошибки.")
    display(Markdown("\n\n".join(text)))
