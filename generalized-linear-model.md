# Generalized Linear Models (GLMs)

alright so we've been through linear regression, statistics, decision trees, and now we're diving into andrew ng's ml notes. we already covered linear regression, LMS method, probabilistic interpretation, and logistic regression. now let's talk about how all of this fits into a bigger picture - **Generalized Linear Models**.

## the setup - what we had before

in regression problems, we had $y|x; \theta \sim N(\mu, \sigma^2)$

in classification, we had $y|x; \theta \sim \text{Bernoulli}(\phi)$

where $\mu$ and $\phi$ were functions of $x$ and $\theta$

## the big reveal - exponential family

turns out both of these are special cases of something called the **exponential family**.

a distribution is in the exponential family if we can write it like:
$$p(y; \eta) = b(y) \exp(\eta^T T(y) - a(\eta))$$

where:

- $\eta$ = **natural parameter** (also called canonical parameter)
- $T(y)$ = **sufficient statistic** (usually just $T(y) = y$)
- $a(\eta)$ = **log partition function** (basically a normalization constant)
- $b(y)$ = base measure

### example 1: bernoulli is exponential family

let's take the bernoulli distribution $p(y; \phi) = \phi^y(1-\phi)^{1-y}$

we can rewrite this as:
$$p(y; \phi) = \exp\left(\log\left(\frac{\phi}{1-\phi}\right) y + \log(1-\phi)\right)$$

so we get:

- natural parameter: $\eta = \log\left(\frac{\phi}{1-\phi}\right)$ (this is the log-odds!)
- solving for $\phi$: $\phi = \frac{1}{1+e^{-\eta}}$

**wait that's the sigmoid function!** this isn't random - it comes directly from the exponential family structure.

- $T(y) = y$
- $a(\eta) = \log(1 + e^\eta)$
- $b(y) = 1$

### example 2: gaussian is exponential family

for $N(\mu, 1)$ (setting $\sigma^2 = 1$ for simplicity):

$$p(y; \mu) = \frac{1}{\sqrt{2\pi}} \exp\left(-\frac{1}{2}y^2\right) \cdot \exp\left(\mu y - \frac{1}{2}\mu^2\right)$$

so:

- natural parameter: $\eta = \mu$
- $T(y) = y$
- $a(\eta) = \eta^2/2$
- $b(y) = \frac{1}{\sqrt{2\pi}} \exp(-y^2/2)$

other members include: multinomial, poisson, gamma, exponential, beta, dirichlet, and more

## the GLM recipe - three assumptions

to build a GLM for a problem, we make three key assumptions:

**1. exponential family distribution**
$$y | x; \theta \sim \text{ExponentialFamily}(\eta)$$

**2. predict expected value**
we want $h(x) = E[y|x]$

(this is why in logistic regression we had $h_\theta(x) = p(y=1|x;\theta) = E[y|x;\theta]$)

**3. linear natural parameter**
$\eta = \theta^T x$ (or $\eta_i = \theta_i^T x$ if $\eta$ is vector-valued)

this third assumption might seem arbitrary but it's really a design choice that makes everything work nicely

## deriving linear regression from GLM

let's see how ordinary least squares emerges from these assumptions:

1. we model $y|x$ as gaussian $N(\mu, \sigma^2)$ where $\mu$ depends on $x$
2. from our exponential family formulation, we know $\mu = \eta$
3. from assumption 3, $\eta = \theta^T x$

putting it together:
$$h_\theta(x) = E[y|x;\theta] = \mu = \eta = \theta^T x$$

boom - linear regression falls out naturally!

## deriving logistic regression from GLM

now for binary classification where $y \in \{0,1\}$:

1. we choose bernoulli distribution to model $y|x$
2. from our exponential family formulation, $\phi = \frac{1}{1+e^{-\eta}}$
3. since $E[y|x;\theta] = \phi$ for bernoulli, we get:

$$h_\theta(x) = E[y|x;\theta] = \phi = \frac{1}{1+e^{-\eta}} = \frac{1}{1+e^{-\theta^T x}}$$

**the sigmoid function emerges naturally** - it's not arbitrary! it's the **canonical response function** for the bernoulli distribution.

## softmax regression - multiclass case

for $k$ classes where $y \in \{1, 2, ..., k\}$, we use the multinomial distribution.

we have parameters $\theta_1, ..., \theta_k$ where each $\theta_i \in \mathbb{R}^d$

the predicted probability for class $i$ is:
$$p(y = i | x; \theta) = \frac{\exp(\theta_i^T x)}{\sum_{j=1}^k \exp(\theta_j^T x)}$$

this is the **softmax function** - it generalizes sigmoid to multiple classes!

### loss function

$$\ell(\theta) = \sum_{i=1}^{n} - \log\left(\frac{\exp(\theta_{y^{(i)}}^T x^{(i)})}{\sum_{j=1}^k \exp(\theta_j^T x^{(i)})}\right)$$

### gradient

$$\frac{\partial \ell(\theta)}{\partial \theta_i} = \sum_{j=1}^{n} \left(\mathbb{1}\{y^{(j)} = i\} - \phi_i^{(j)}\right) x^{(j)}$$

where $\phi_i^{(j)} = \frac{\exp(\theta_i^T x^{(j)})}{\sum_k \exp(\theta_k^T x^{(j)})}$ is the predicted probability

## the beautiful unity

| problem               | distribution | response function $g(\eta)$       | algorithm           |
| --------------------- | ------------ | --------------------------------- | ------------------- |
| continuous prediction | gaussian     | $g(\eta) = \eta$                  | linear regression   |
| binary classification | bernoulli    | $g(\eta) = \frac{1}{1+e^{-\eta}}$ | logistic regression |
| multi-class           | multinomial  | $g(\eta) = \text{softmax}(\eta)$  | softmax regression  |
| count data            | poisson      | $g(\eta) = e^\eta$                | poisson regression  |

### key terminology

- **canonical response function** $g(\eta)$: maps natural parameter to expected value
- **canonical link function** $g^{-1}$: the inverse mapping

for logistic regression:

- response function = sigmoid
- link function = logit (log-odds)

## why this matters

what seemed like arbitrary choices (sigmoid function, linear predictions) are actually principled consequences of:

1. choosing appropriate probability distributions for our data
2. working within the exponential family framework
3. making the natural parameter linear in our inputs

this unified view gives us a systematic recipe: pick an exponential family distribution that matches your data type, apply the GLM framework, and derive your learning algorithm!

the similar-looking update rules across different algorithms (remember how logistic regression and linear regression had identical-looking gradient updates?) aren't coincidence - they're consequences of this deeper mathematical structure.
