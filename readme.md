it all started with one person who was trying to find patterns, hence the 1st concept itself is **linear regression**

# linear regression

read the 1st paper , well here is summary of what i read, understood and learnt

well Francis Galton wanted to quantify how physical traits (like height) are inherited.
Not just “tall parents → tall kids,” but how much tallness carries over statistically.

he was obessed with the idea,
He chose stature (height) because:

- It’s measurable with high precision,
- It’s stable in adults,
- And there was already a lot of data on it.

## Setup

He collected data as:

- Heights of 205 families, ~930 children.
- Heights of 783 brothers across 295 families.
- Converted all female heights to “male equivalents” (×1.08 multiplier) so the whole dataset could be treated uniformly.

He plotted distributions of height as ogives — basically cumulative curves of how many people are below a given height.

He then defined:

- Mean: average stature in population.
- Quartile Deviation (p): half the difference between upper and lower quartiles — a measure of spread (like SD but for quartiles).

## Heart of Paper

Galton noticed that:

```
Children of tall parents tend to be tall, but not as tall as their parents.
Likewise, children of short parents are short, but not as short.
```

He called this phenomenon **“regression toward mediocrity.”**

He quantified it:

- Plot **mid-parent** height (average of father & mother) vs child height.
- Fit a straight line through the points.

He found:

> The slope ≈ 2/3.

Meaning:

- If parents are 3 inches taller than average, their children are ~2 inches taller than average (on average).
- That’s regression coefficient = 2/3.

That simple ratio is what we now call the regression coefficient.
Hence concept was invented.

# Formula

Galton wanted a general mathematical law linking relatives’ heights.

He introduces:

`p`: the quartile deviation in the population.

`f`: the quartile deviation within a kinship group (e.g., among brothers).

`w`: the “ratio of regression” — how strongly relatives resemble each other.

His core relationship:

$$
w^2 p^2 + f^2 = p^2
$$

variation among relatives + regression effect still reproduces the total population variance.

He found empirically:

$$
p \approx 1.7"
$$

$$
w = \frac{2}{3}
$$

$$
f \approx 1.27"
$$

He repeated this for siblings, uncles, grandparents, etc., estimating how resemblance weakens as genetic distance increases.

**the closer the relation, the steeper the regression slope**, but never 1:1.

## 5. The Conceptual Breakthrough

Galton realized:
Even though _traits_ are heritable, _variation persists_ because inheritance is **blended**, not exact.

He saw heredity as statistical, not deterministic : a revolutionary idea in 1886.

His “regression” concept introduced:

- **Regression line** (average relation between two variables),
- **Correlation** (formalized later by Karl Pearson, Galton’s mentee),
- The birth of **statistical heredity models** → foundation of quantitative genetics.

So every modern regression equation(even ML linear regression) descends conceptually from this paper.

---

## 🔬 6. The Appendix (by J.D. Hamilton Dickson)

This part extends Galton’s intuition into **geometry**:

- He visualizes frequency distributions as **surfaces in 3D space** - height frequency vs. stature of one relative vs. another.
- Cross-sections of this surface are **ellipses of correlation**.

That geometric insight became the modern **bivariate normal distribution** and **correlation ellipse**.
It’s literally the first time correlation was visualized in mathematical space.

---

# Limitations & Biases

Galton’s work was genius, but also primitive in some ways:

- He assumed height followed a perfect normal distribution.
- His dataset was small and not fully representative.
- He blended male/female data by a crude ratio (1.08).
- And he over generalised “regression to the mean” into heredity of all traits which later fueled eugenic arguments.

Still, the math itself was clean and sound hence _the concept survived_.

a mere implementation of same is [here](./linear-reg-galton.py)

same thing generates the below given image:
![img](./Galton_Figure.jpg)

---

---

# Theoretical Statistics – Summary

## 1. Data and Errors

Data can be distributed in various ways, e.g., **linear regression** ((x) vs (y)), but real data always contains **errors**.

**Fisher introduced:**

- **Criterion of Consistency:** Estimates should converge to true parameters as sample size increases.
- **Criterion of Efficiency:** Choose statistics that minimize error.
- **Criterion of Sufficiency:** Statistics should summarize all relevant information in the sample.

---

## 2. Measuring Error

### Mean Error (ME)

The **Mean Error** measures the average difference between predicted ((\hat{y}\_i)) and actual ((y_i)) values:

$$
\text{ME} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)
$$

- (n) = number of data points
- (\hat{y}\_i) = predicted value for the (i)-th data point
- (y_i) = actual value

> **Note:** ME can be positive or negative; it shows bias in predictions.

### Mean Squared Error (MSE)

The **Mean Squared Error** measures the average squared difference:

$$
\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2
$$

- Penalizes large deviations more than small ones.
- Useful to assess overall accuracy of predictions.

**Comparison:**

| Metric | Formula                                 | Interpretation                                    |
| ------ | --------------------------------------- | ------------------------------------------------- |
| ME     | (\frac{1}{n} \sum (\hat{y}\_i - y_i))   | Average error; shows bias                         |
| MSE    | (\frac{1}{n} \sum (\hat{y}\_i - y_i)^2) | Average squared error; penalizes large deviations |

---

## 3. Bivariate Normal Distribution

For a bivariate normal distribution:

$$
df \propto \frac{1}{2\pi\sigma_1\sigma_2\sqrt{1-r^2}} \exp\Bigg\{-\frac{1}{1-r^2} \Big[ \frac{(\theta_1-\bar{\theta})^2}{2\sigma_1^2} - \frac{2r (\theta_1-\bar{\theta})(\theta_2-\bar{\theta})}{2\sigma_1\sigma_2} + \frac{(\theta_2-\bar{\theta})^2}{2\sigma_2^2} \Big] \Bigg\} d\theta_1 d\theta_2
$$

check for correct:

$$
df \propto
\frac{1}{2\pi\sigma_1\sigma_2\sqrt{1-r^2}}
\exp\left(
-\frac{1}{1-r^2}
\left[
\frac{(\theta_1-\bar{\theta})^2}{2\sigma_1^2}
- \frac{2r(\theta_1-\bar{\theta})(\theta_2-\bar{\theta})}{2\sigma_1\sigma_2}
+ \frac{(\theta_2-\bar{\theta})^2}{2\sigma_2^2}
\right]
\right)
\, d\theta_1\, d\theta_2
$$

### Marginal Distribution of (\theta_1)

$$
df = \frac{1}{\sigma_1\sqrt{2\pi}} \exp\Big[-\frac{(\theta_1-\bar{\theta})^2}{2\sigma_1^2}\Big] , d\theta_1
$$

### Conditional Distribution of (\theta_2) given (\theta_1)

$$
df = \frac{1}{\sigma_2\sqrt{2\pi}\sqrt{1-r^2}} \exp\Bigg[-\frac{1}{2(1-r^2)}\Big(\frac{r(\theta_1-\bar{\theta})}{\sigma_1} - \frac{\theta_2-\bar{\theta}}{\sigma_2}\Big)^2\Bigg] d\theta_2
$$

**Independence Condition:** If the conditional distribution of (\theta_2) does not depend on (\theta_1):

$$
r \sigma_2 = \sigma_1
$$

> Conclusion: (\sigma_1 < \sigma_2), and the efficiency of (\theta_2) is measured by (r^2) (correlation with (\theta_1)).

---

## 4.Probability and Maximum Likelihood

For a sample of (n) observations with (x) successes and (y) failures:

$$
P(\text{sample}) = \frac{n!}{x! y!} p^x (1-p)^y
$$

- **Maximum Likelihood Estimate (MLE):**

$$
\hat{p} = \frac{x}{n}
$$

- Prior probability before observing data: (dp)
- Posterior probability (after observing data):

$$
dP(p) \propto p^x (1-p)^y , dp
$$

### Example: Transform (p) to (\sin \theta)

$$
\sin \theta = 2p-1 \implies P(\text{sample}) = \frac{n!}{2^n x! y!} (1+\sin \theta)^x (1-\sin \theta)^y
$$

- Log-likelihood:

$$
\ell(\theta) = x \log(1+\sin \theta) + y \log(1-\sin \theta) - n \log 2
$$

- Differentiate w.r.t (\theta):

$$
\frac{x \cos \theta}{1 + \sin \theta} - \frac{y \cos \theta}{1 - \sin \theta} = 0
$$

- Solve:

$$
df = \frac{\cos \theta}{2} d\theta
$$

- **Bayesian view:** Likelihood (\propto p^x (1-p)^y), maximum at (p = x/n)
- Standard deviation:

$$
\sigma = \sqrt{\frac{p(1-p)}{n}}
$$

> Fisher worked on both **continuous** and **discrete** distributions, laying the foundation of modern statistics.

---
