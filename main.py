import math
import matplotlib.pyplot as plt

n = 1000
a = 16807
b = 16807
M = 2 ** 31 - 1
K = 64

a2 = 48271
b2 = 123456789

def acg_generator(a, b, m):
    x = a
    while True:
        x = (b + x) % m
        yield x / m

def mcg_generator(a, b, m):
    x = a
    while True:
        x = (b * x) % m
        yield x / m

gen1 = mcg_generator(a, b, M)
mcg_samples = [next(gen1) for _ in range(n)]

genA = mcg_generator(a, b, M)
genB = acg_generator(a2, b2, M)

V = [next(genA) for _ in range(K)]
mm_samples = []
for _ in range(n):
    y = next(genB)
    j = int(y * K)
    if j == K:
        j = K - 1
    mm_samples.append(V[j])
    V[j] = next(genA)

def sample_mean(xs):
    return sum(xs) / len(xs)

def sample_variance(xs):
    m = sample_mean(xs)
    return sum((x - m)**2 for x in xs) / (len(xs) - 1)

def kolm_statistic(xs):
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    D = max(abs((i+1)/n - xs_sorted[i]) for i in range(n))
    return D

def chi2_statistic(xs, bins=10):
    counts = [0]*bins
    for x in xs:
        idx = int(x * bins)
        if idx == bins:
            idx = bins - 1
        counts[idx] += 1
    expected = len(xs) / bins
    chi2 = sum((c - expected)**2 / expected for c in counts)
    return chi2, counts

mcg_mean = sample_mean(mcg_samples)
mcg_var = sample_variance(mcg_samples)
mm_mean = sample_mean(mm_samples)
mm_var = sample_variance(mm_samples)

mcg_D = kolm_statistic(mcg_samples)
mm_D = kolm_statistic(mm_samples)

mcg_chi2, mcg_counts = chi2_statistic(mcg_samples, bins=10)
mm_chi2, mm_counts = chi2_statistic(mm_samples, bins=10)

ks_critical = math.sqrt(-0.5 * math.log(0.05 / 2)) / math.sqrt(n)
chi2_crit_df9 = 16.918978

results = {
    'mcg': {
        'mean': mcg_mean,
        'variance': mcg_var,
        'KS_D': mcg_D,
        'KS_reject': mcg_D > ks_critical,
        'KS_critical': ks_critical,
        'Chi2_stat': mcg_chi2,
        'Chi2_counts': mcg_counts,
        'Chi2_reject': mcg_chi2 > chi2_crit_df9,
        'Chi2_critical': chi2_crit_df9
    },
    'maclaren_marsaglia': {
        'mean': mm_mean,
        'variance': mm_var,
        'KS_D': mm_D,
        'KS_reject': mm_D > ks_critical,
        'KS_critical': ks_critical,
        'Chi2_stat': mm_chi2,
        'Chi2_counts': mm_counts,
        'Chi2_reject': mm_chi2 > chi2_crit_df9,
        'Chi2_critical': chi2_crit_df9
    }
}

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.hist(mcg_samples, bins=10, range=(0,1))
plt.title('Histogram: MCG (mult=16807)')

plt.subplot(1,2,2)
plt.hist(mm_samples, bins=10, range=(0,1))
plt.title('Histogram: MacLaren-Marsaglia (K=64)')

plt.tight_layout()
plt.show()

print(results)

