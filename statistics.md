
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
| ME     |   `(1/n) Σ (ŷᵢ - yᵢ)`  | Average error; shows bias                         |
| MSE    | $$(\frac{1}{n} \sum (\hat{y}\_i - y_i)^2)  (1/n) sum (y_hat_i - y_i)^2$$| Average squared error; penalizes large deviations |

---

## 3. Bivariate Normal Distribution

For a bivariate normal distribution:

$$
df \propto \frac{1}{2\pi\sigma_1\sigma_2\sqrt{1-r^2}} \exp\Bigg\{-\frac{1}{1-r^2} \Big[ \frac{(\theta_1-\bar{\theta})^2}{2\sigma_1^2} - \frac{2r (\theta_1-\bar{\theta})(\theta_2-\bar{\theta})}{2\sigma_1\sigma_2} + \frac{(\theta_2-\bar{\theta})^2}{2\sigma_2^2} \Big] \Bigg\} d\theta_1 d\theta_2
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

> Conclusion: $\sigma_1 < \sigma_2$, and the efficiency of $\theta_2$ is measured by $r^2$ (correlation with $\theta_1$).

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