import math
import random
import scipy.stats as stats
import matplotlib.pyplot as plt
import numpy as np

def poisson_rv(lmbda):
    L = math.exp(-lmbda)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= random.random()
    return k - 1


def geometric_rv(p):
    return math.floor(math.log(1 - random.random()) / math.log(1 - p)) + 1


def mean(sample):
    return sum(sample) / len(sample)


def variance(sample):
    m = mean(sample)
    return sum((x - m) ** 2 for x in sample) / (len(sample) - 1)


def chi2_test_poisson(sample, lmbda, alpha=0.05):
    max_val = max(sample)
    observed = [0] * (max_val + 2)

    for x in sample:
        if x < max_val:
            observed[x] += 1
        else:
            observed[max_val] += 1

    expected = []
    observed_grouped = []
    k = 0
    current_observed = 0
    current_expected = 0

    total_prob = 0
    for i in range(len(observed)):
        if i < max_val:
            p_i = (lmbda ** i) * math.exp(-lmbda) / math.factorial(i)
        else:
            p_i = 1 - total_prob

        if current_expected + p_i * len(sample) < 5 and i < max_val:
            current_observed += observed[i]
            current_expected += p_i * len(sample)
        else:
            if current_expected > 0:
                observed_grouped.append(current_observed)
                expected.append(current_expected)
            current_observed = observed[i]
            current_expected = p_i * len(sample)
            k += 1
        total_prob += p_i

    if current_expected > 0:
        observed_grouped.append(current_observed)
        expected.append(current_expected)

    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed_grouped, expected))

    df = len(observed_grouped) - 1

    critical_value = stats.chi2.ppf(1 - alpha, df)

    return chi2, critical_value, chi2 > critical_value


def chi2_test_geometric(sample, p, alpha=0.05):
    max_val = max(sample)
    observed = [0] * (max_val + 2)

    for x in sample:
        if x < max_val:
            observed[x] += 1
        else:
            observed[max_val] += 1

    expected = []
    observed_grouped = []
    k = 0
    current_observed = 0
    current_expected = 0

    total_prob = 0
    for i in range(1, len(observed)):
        if i < max_val:
            p_i = p * (1 - p) ** (i - 1)
        else:
            p_i = 1 - total_prob

        if current_expected + p_i * len(sample) < 5 and i < max_val:
            current_observed += observed[i]
            current_expected += p_i * len(sample)
        else:
            if current_expected > 0:
                observed_grouped.append(current_observed)
                expected.append(current_expected)
            current_observed = observed[i]
            current_expected = p_i * len(sample)
        total_prob += p_i

    if current_expected > 0:
        observed_grouped.append(current_observed)
        expected.append(current_expected)

    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed_grouped, expected))

    df = len(observed_grouped) - 1

    critical_value = stats.chi2.ppf(1 - alpha, df)

    return chi2, critical_value, chi2 > critical_value


n = 1000
lambda_poisson = 0.7
p_geometric = 0.2

print("1) Моделирование реализаций СВ:")
poisson_sample = [poisson_rv(lambda_poisson) for _ in range(n)]
geometric_sample = [geometric_rv(p_geometric) for _ in range(n)]

print(f"Пуассон: первые 10 значений: {poisson_sample[:10]}")
print(f"Геометрическое: первые 10 значений: {geometric_sample[:10]}")

print("\n2) Оценки математического ожидания и дисперсии:")

poisson_mean = mean(poisson_sample)
poisson_var = variance(poisson_sample)
true_poisson_mean = lambda_poisson
true_poisson_var = lambda_poisson

print(f"Пуассон:")
print(f"  Выборочное среднее: {poisson_mean:.4f}, Истинное: {true_poisson_mean:.4f}")
print(f"  Выборочная дисперсия: {poisson_var:.4f}, Истинное: {true_poisson_var:.4f}")

geometric_mean = mean(geometric_sample)
geometric_var = variance(geometric_sample)
true_geometric_mean = 1 / p_geometric
true_geometric_var = (1 - p_geometric) / (p_geometric ** 2)

print(f"Геометрическое:")
print(f"  Выборочное среднее: {geometric_mean:.4f}, Истинное: {true_geometric_mean:.4f}")
print(f"  Выборочная дисперсия: {geometric_var:.4f}, Истинное: {true_geometric_var:.4f}")

print("\n3) Критерии хи-квадрат Пирсона:")

chi2_poisson, critical_poisson, reject_poisson = chi2_test_poisson(poisson_sample, lambda_poisson)
print(f"Пуассон: χ² = {chi2_poisson:.4f}, Критическое значение = {critical_poisson:.4f}")
print(f"  Гипотеза отвергается: {reject_poisson}")

chi2_geometric, critical_geometric, reject_geometric = chi2_test_geometric(geometric_sample, p_geometric)
print(f"Геометрическое: χ² = {chi2_geometric:.4f}, Критическое значение = {critical_geometric:.4f}")
print(f"  Гипотеза отвергается: {reject_geometric}")

print("\n4) Проверка вероятности ошибки I рода:")


def check_type1_error(n_simulations=1000, sample_size=1000):
    """Проверка вероятности ошибки I рода"""
    poisson_rejections = 0
    geometric_rejections = 0

    for _ in range(n_simulations):
        poisson_sim = [poisson_rv(lambda_poisson) for _ in range(sample_size)]
        geometric_sim = [geometric_rv(p_geometric) for _ in range(sample_size)]

        chi2_p, crit_p, reject_p = chi2_test_poisson(poisson_sim, lambda_poisson)
        if reject_p:
            poisson_rejections += 1

        chi2_g, crit_g, reject_g = chi2_test_geometric(geometric_sim, p_geometric)
        if reject_g:
            geometric_rejections += 1

    poisson_error_rate = poisson_rejections / n_simulations
    geometric_error_rate = geometric_rejections / n_simulations

    return poisson_error_rate, geometric_error_rate


n_simulations = 100
poisson_error, geometric_error = check_type1_error(n_simulations, 1000)

print(f"Вероятность ошибки I рода для Пуассона: {poisson_error:.4f} (при ε=0.05)")
print(f"Вероятность ошибки I рода для геометрического: {geometric_error:.4f} (при ε=0.05)")

print("\nДополнительно: проверка критериями 'чужих' распределений:")

chi2_poisson_on_geom, crit_poisson_on_geom, reject_poisson_on_geom = chi2_test_poisson(geometric_sample, lambda_poisson)
print(f"Критерий Пуассона на геометрической выборке: отвергается = {reject_poisson_on_geom}")

chi2_geom_on_poisson, crit_geom_on_poisson, reject_geom_on_poisson = chi2_test_geometric(poisson_sample, p_geometric)
print(f"Критерий геометрического на пуассоновской выборке: отвергается = {reject_geom_on_poisson}")

fig, axes = plt.subplots(2, 2, figsize=(12, 10))

poisson_values, poisson_counts = np.unique(poisson_sample, return_counts=True)
poisson_probs = [stats.poisson.pmf(k, lambda_poisson) for k in poisson_values]

axes[0, 0].bar(poisson_values, poisson_counts/len(poisson_sample), alpha=0.7, label='Эмпирическое')
axes[0, 0].plot(poisson_values, poisson_probs, 'ro-', label='Теоретическое')
axes[0, 0].set_xlabel('Значение')
axes[0, 0].set_ylabel('Вероятность')
axes[0, 0].set_title('Распределение Пуассона (λ=0.7)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

poisson_ecdf = np.cumsum(poisson_counts)/len(poisson_sample)
poisson_tcdf = [stats.poisson.cdf(k, lambda_poisson) for k in poisson_values]

axes[0, 1].step(poisson_values, poisson_ecdf, where='post', label='Эмпирическое')
axes[0, 1].plot(poisson_values, poisson_tcdf, 'ro-', label='Теоретическое')
axes[0, 1].set_xlabel('Значение')
axes[0, 1].set_ylabel('Вероятность')
axes[0, 1].set_title('Кумулятивное распределение Пуассона')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

geom_values, geom_counts = np.unique(geometric_sample, return_counts=True)
geom_probs = [stats.geom.pmf(k, p_geometric) for k in geom_values]

max_show = 15
show_mask = geom_values <= max_show

axes[1, 0].bar(geom_values[show_mask], geom_counts[show_mask]/len(geometric_sample),
               alpha=0.7, label='Эмпирическое')
axes[1, 0].plot(geom_values[show_mask], [stats.geom.pmf(k, p_geometric) for k in geom_values[show_mask]],
               'ro-', label='Теоретическое')
axes[1, 0].set_xlabel('Значение')
axes[1, 0].set_ylabel('Вероятность')
axes[1, 0].set_title('Геометрическое распределение (p=0.2)')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

geom_ecdf = np.cumsum(geom_counts)/len(geometric_sample)
geom_tcdf = [stats.geom.cdf(k, p_geometric) for k in geom_values]

axes[1, 1].step(geom_values, geom_ecdf, where='post', label='Эмпирическое')
axes[1, 1].plot(geom_values, geom_tcdf, 'ro-', label='Теоретическое')
axes[1, 1].set_xlabel('Значение')
axes[1, 1].set_ylabel('Вероятность')
axes[1, 1].set_title('Кумулятивное геометрическое распределение')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()