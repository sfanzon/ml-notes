# Machine Learning, Data Science, Optimisation & Scientific ML — Extended Programme

## Goal

Over roughly a year or longer, become able to:

- analyse real datasets confidently in Python;
- use NumPy, pandas, matplotlib, SQL and scikit-learn fluently;
- understand the mathematical foundations of statistical and machine learning;
- develop statistical modelling judgement: choosing likelihoods, checking assumptions, diagnosing misspecification, and distinguishing prediction, description and explanation;
- build and evaluate regression and classification models correctly;
- use cross-validation, calibration, uncertainty estimates and leakage-safe pipelines;
- understand and implement core numerical and convex optimisation methods;
- understand kernels, SVMs, learning theory and probabilistic ML;
- understand neural networks and use PyTorch competently;
- understand CNNs and embeddings, plus enough attention/transformer vocabulary to follow current ML discussions;
- understand Gaussian processes; treat modern generative models as an optional orientation unless they become relevant;
- connect optimisation, Bayesian modelling and machine learning to inverse problems;
- read ML papers without being lost in the terminology;
- write clean, reproducible research/data-science code;
- translate applied mathematics into working numerical and ML software without treating libraries as black boxes;
- use PyTorch confidently for model construction, training, diagnostics and scientific-ML experiments;
- use JAX for automatic differentiation, vectorisation, compilation and differentiable scientific computing;
- complete and communicate one substantial classical-versus-learned inverse-problems/scientific-ML project;
- participate regularly in the ML/scientific-ML community rather than postponing interaction until I feel ready;
- be technically credible for applied data-science / ML / optimisation roles and well prepared to begin research in an ML area close to my mathematical background.

The objective is **depth in the core**, not encyclopaedic coverage.

This programme is not intended to reproduce an entire MSc or several Stanford courses. It is a graduate-level bridge from an existing applied-mathematics background to practical ML, optimisation and scientific ML. Units 1–24 preserve the original core; the later units turn that foundation into sustained coding practice, deeper PyTorch/JAX competence, community participation and a substantial project.

The numbering gives the programme an order, **not a deadline**. A nominal “week” is a study unit: a familiar unit may take one calendar week, a difficult unit may take two or three, and a project unit may remain open until its evidence is credible. At 10–12 hours/week, a realistic duration is approximately **12–18 months**, with no penalty for taking longer. Progress when the output and test for a unit are met, not because the calendar has moved on.

***

# Time commitment

Target:

**10–12 hours/week**

A lighter week of **6–8 hours is acceptable**. Continue the material into the following week rather than skipping it.

Typical week:

- 1.5–2.5 h reading / mathematics;
- 1–2 h mathematical exercises / derivations;
- **6–8 h coding / experiments / project work**;
- 30–60 min notes.

Coding should normally occupy **65–75% of the available time**. A book chapter or lecture is an input to an implementation, experiment or project decision—not the main unit of progress.

Do not compensate for a missed week by doubling the next one. Resume from the next concrete action in the learning log.

***

# Weekly study rule

For each important topic:

1. **Read** enough to understand the central ideas.
2. **Derive** the important equations myself.
3. **Solve 3–5 mathematical questions/problems.**
4. **Implement** the important computational object when educationally useful.
5. **Experiment** with it rather than merely getting code to run.
6. **Write 5–10 lines** about what I learned and what remains unclear.
7. **Commit the code**, with a short README or experiment note stating what was tested and what happened.

The point is to avoid passive textbook reading.

For core implementations, use AI primarily **after the first attempt** for debugging, code review, tests and clarification. I should be able to explain the code I keep.

For foundational methods, use the recurring sequence:

$$
\text{derive}
\rightarrow
\text{implement from scratch}
\rightarrow
\text{test numerically}
\rightarrow
\text{compare with a library}
\rightarrow
\text{interpret failure modes}.
$$

***

# Core resources

Use a small number of resources. The aim is **one main source per topic + documentation + code**, not a large reading list.

Do not read any of these books cover to cover unless a week explicitly requires it.

## Scientific Python and purposeful coding

**Scientific Python Lectures**

Use in Weeks 1–6 and revisit as needed for NumPy, SciPy, matplotlib, numerical linear algebra, optimisation, debugging and performance. This is the principal bridge into Python: learn the language through numerical problems rather than through a generic programming syllabus.

**Inria scikit-learn MOOC**

Use selected notebooks and exercises alongside Weeks 8–13. Prefer sections that reinforce preprocessing, model selection, evaluation and leakage-safe pipelines. It complements ISLP with executable practice; it does not replace the statistical reasoning in ISLP.

The recurring coding sequence is:

- write the mathematical method in plain NumPy where educationally useful;
- test it on synthetic data where the answer or behaviour is known;
- compare with SciPy, scikit-learn or CVXPY;
- reproduce the key calculation in PyTorch once tensors and autograd are introduced;
- turn mature exercises into small tested modules rather than leaving everything in notebooks.

## Statistical learning

**James, Witten, Hastie, Tibshirani & Taylor — _An Introduction to Statistical Learning with Applications in Python (ISLP)_**

Main statistical-learning spine.

Use for:

- statistical learning;
- regression;
- classification;
- resampling;
- regularisation;
- trees and ensembles;
- PCA and clustering.

Use the **scikit-learn User Guide** continuously alongside it.

## Statistical modelling and inference

**Gelman, Hill & Vehtari — _Regression and Other Stories_**

Use selectively alongside Weeks 8–10 and 14.

Use it for:

- thinking in terms of a data-generating process;
- regression assumptions and diagnostics;
- transformations and interactions;
- prediction versus explanation;
- choosing likelihoods and links;
- model checking;
- partial pooling and hierarchical structure.

**David Spiegelhalter — _The Art of Statistics_**

Use selectively, especially around Week 7, as a conceptual companion for:

- sampling and uncertainty;
- estimation;
- testing;
- prediction;
- communicating uncertainty.

It is not a technical spine and should be read for statistical judgement rather than formulas.

**Bruce, Bruce & Gedeck — _Practical Statistics for Data Scientists_**

Use selected material in Week 7 for bootstrap, resampling, permutation tests, effect sizes and practical uncertainty.

## Bayesian modelling

**Richard McElreath — _Statistical Rethinking_**

Main intuition-first Bayesian companion.

Use selectively in Weeks 8, 9, 14 and 22 for:

- priors, likelihoods and posteriors;
- generative modelling;
- prior and posterior predictive simulation;
- hierarchical models and partial pooling;
- posterior predictive checking.

Do not turn the programme into a separate Bayesian-statistics course.

**Kevin Murphy — _Probabilistic Machine Learning: An Introduction_**

Use selectively for probabilistic ML, latent-variable models, mixture models, EM, Bayesian linear regression and Gaussian processes.

## Optimisation and the applied-mathematics bridge

**Steven L. Brunton — _Optimization: A Bootcamp for Machine Learning, Inverse Problems, and Control_**

Main optimisation spine.

Use it as the default first reference because it connects the optimisation directly to the later ML, Bayesian and inverse-problem material.

Use especially:

- Ch. 1–2 — optimisation bootcamp and gradient methods;
- Ch. 4 — least-squares regression;
- Ch. 5 — nonsmooth optimisation;
- Ch. 6 — constraints and duality;
- Ch. 7 — Bayesian modelling and estimation;
- Ch. 8 — inverse problems;
- Ch. 10 — machine learning, automatic differentiation and neural-network optimisation.

**Brunton & Kutz — _Data-Driven Science and Engineering_, 2nd ed.**

Recurring applied-mathematics / ML companion rather than a book to read sequentially.

Use selectively for:

- SVD and low-rank modelling;
- sparsity and compressed sensing;
- regression and model selection;
- clustering and classification;
- neural networks;
- data-driven dynamical systems;
- reduced-order modelling and physics-informed ML.

### Deeper optimisation references

**Nocedal & Wright — _Numerical Optimization_**

Use when a deeper treatment of line search, Newton/quasi-Newton methods, convergence or numerical optimisation is useful.

**Boyd & Vandenberghe — _Convex Optimization_**

Use when a deeper treatment of convexity, duality, KKT conditions or constrained convex optimisation is useful.

These are **references**, not the main weekly spine.

Use the **SciPy optimisation documentation** and **CVXPY documentation** throughout.

## Practical machine-learning implementation

Primary implementation references:

- NumPy documentation;
- pandas documentation;
- matplotlib documentation;
- scikit-learn documentation;
- SciPy documentation;
- PyTorch documentation.

Begin small PyTorch comparisons in Weeks 3–4; do not wait until the dedicated deep-learning phase. Weeks 18–21 introduce the main concepts, and Units 29–36 develop PyTorch fluency more deeply.

**Optional companion:** Raschka, Liu & Mirjalili — _Machine Learning with PyTorch and Scikit-Learn_.

Use it only when a fuller worked implementation would help.

## Deep learning

**Simon Prince — _Understanding Deep Learning_**

Main conceptual deep-learning text.

Use the **official PyTorch tutorials** as the main implementation resource.

PyTorch is the first deep-learning framework. JAX comes later, after training loops, autograd and evaluation are no longer novel.

## Course and lecture companions

These are selective companions, not additional courses to complete in full.

**UC Berkeley CS 189/289A, Spring 2026 — primary recorded ML course**

Use the public Spring 2026 schedule as the main coherent course through the essential ML core. Follow Lectures 2–20, the corresponding discussion worksheets/walkthroughs and Homework 1–3 where accessible. This covers data tools, probability, Gaussian models, regression, classification, optimisation, neural networks, backpropagation and CNNs. Stop before the transformer/LLM/agent block unless it becomes relevant.

The course does not replace the scientific-Python foundation, deeper statistical modelling, inverse-problems work, JAX or the capstone. There is also no external grading/autograder, and some linked coding environments may require an account. When a Berkeley exercise is inaccessible or lacks a usable solution, substitute a matching public CS229 problem or an implementation-bank exercise.

**Stanford CS229 — Andrew Ng / Anand Avati; theory and exercise fallback**

Use its public notes and selected archived problem sets for regression, classification, kernels, learning theory, clustering, EM and PCA when they add mathematical depth or replace an inaccessible Berkeley exercise. Do not try to follow CS189 and CS229 in parallel.

**Cornell CS4780 — Kilian Weinberger**

Use selectively when a second explanation or a different set of exercises is useful, especially for regularised linear models, kernels, boosting, online learning and deep networks. Do not duplicate CS229 systematically.

**Gilbert Strang — MIT 18.065 / _Linear Algebra and Learning from Data_**

Use selectively for SVD, low-rank approximation, least squares, covariance/PCA and the linear-algebra structure behind optimisation and neural networks. This is a targeted refresher, not introductory linear algebra.

**Brunton & Kutz — _Data-Driven Science and Engineering_** remains the main applied-mathematics-to-ML bridge. Use its lectures, exercises, data and code to connect mathematical objects to computation.

The other names discussed are deliberately not separate core strands: Patrick Winston is mainly useful for classical-AI perspective, Bing Brunton for a computational-neuroscience direction, and Rich Radke for image/signal-processing depth. Use Radke selectively if the capstone becomes an imaging inverse problem; otherwise these resources would broaden the programme without advancing its central goal.

## Recorded lectures — selective route

The recordings are companions to the coding work, not additional courses to watch from beginning to end. Normally watch at most one or two relevant lectures in a study unit, then derive or code the idea.

### Core recordings

- **Inria scikit-learn MOOC:** [official video playlist](https://www.youtube.com/playlist?list=PL2okA_2qDJ-m44KooOI7x8tu85wr4ez4f), paired with the [executable course](https://inria.github.io/scikit-learn-mooc/). Use selected videos in Weeks 8–13.
- **UC Berkeley CS 189/289A, Spring 2026:** [official schedule with public lecture videos, discussions and assignments](https://eecs189.org/sp26/). This is the default recorded ML spine. Follow Lectures 2–20 and the matching essential exercises; stop before the transformer/LLM/agent block.
- **Stanford CS229 fallback:** if a Berkeley topic or assignment is inaccessible, use [Anand Avati's Summer 2019 recordings](https://www.youtube.com/playlist?list=PLoROMvodv4rNH7qL6-efu_q2_bPuy0adh), [Andrew Ng's Autumn 2018 recordings](https://www.youtube.com/playlist?list=PLoROMvodv4rMiGQp3WXShtMGgzqpfVfbU), or the [public Summer 2020 notes and problem sets](https://cs229.stanford.edu/summer2020/). Do not duplicate the full courses.
- **Gilbert Strang, MIT 18.065:** [complete MIT OpenCourseWare video gallery](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/video_galleries/video-lectures/). Prioritise SVD/low rank, least squares, optimisation and backpropagation lectures when they match Weeks 1–6, 16, 18–19 or Unit 25.
- **Brunton & Kutz, _Data-Driven Science and Engineering_:** [chapter-organised lecture site](https://www.databookuw.com/). Use only the SVD, sparsity, regression, neural-network and dynamical-systems recordings required by the corresponding units.
- **Official PyTorch beginner series:** [videos with matching runnable tutorials](https://docs.pytorch.org/tutorials/beginner/intro.html). Use in Weeks 18–20 and Units 29–33.

### Optional recordings

- **Kilian Weinberger, Cornell CS4780:** [Fall 2018 playlist](https://www.youtube.com/playlist?list=PLl8OlHZGYOQ7bkVbuRthEsaLr7bONzbXS) with [lecture notes](https://www.cs.cornell.edu/courses/cs4780/2018fa/lectures/). Use only when CS229's explanation or exercises are insufficient.
- **Patrick Winston, MIT 6.034:** [MIT OpenCourseWare lecture videos](https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/resources/lecture-videos/). This is intellectual enrichment in classical AI, not part of the essential ML path.

The **Scientific Python Lectures** are primarily written, executable teaching material rather than a recording series. Use them at the keyboard; do not replace them with passive video consumption.

## Learning theory

Use selected CS229 learning-theory notes or selected parts of:

**Shalev-Shwartz & Ben-David — _Understanding Machine Learning_**

Only the core ideas are required. Week 15 is an orientation week, not a proof-heavy learning-theory course.

## SQL

Use one short interactive resource such as **SQLBolt**.

Learn only:

- SELECT / WHERE;
- GROUP BY;
- JOIN;
- subqueries;
- window functions.

## Optional conceptual reading

These are not scheduled requirements. Read them when I want something lighter that improves the conceptual map:

- Efron & Hastie — _Computer Age Statistical Inference_;
- Ananthaswamy — _Why Machines Learn_;
- _How to Talk to AI_ and other current, accessible books in the same spirit;
- Fleuret — _The Little Book of Deep Learning_;
- Narayanan & Kapoor — _AI Snake Oil_;
- Huyen — _AI Engineering_, selectively for the current systems landscape;
- Pearl & Mackenzie — _The Book of Why_.

Keep this as a light, current-AI strand: roughly 20–30 minutes once or twice a week, or an occasional weekend chapter. Its purpose is intellectual orientation and motivation. Do not let it displace coding, derivations or experiments, and do not turn it into another syllabus.

***

# Reference only

Useful when a particular problem requires them, but not part of the core reading schedule:

- McKinney — _Python for Data Analysis_;
- Harrell — _Regression Modeling Strategies_;
- Gelman et al. — _Bayesian Data Analysis_;
- Hyndman & Athanasopoulos — _Forecasting: Principles and Practice_;
- Huyen — _Designing Machine Learning Systems_;
- Hastie, Tibshirani & Friedman — _The Elements of Statistical Learning_;
- Hansen — _Discrete Inverse Problems: Insight and Algorithms_;
- Sanz-Alonso, Stuart & Taeb — _Inverse Problems and Data Assimilation_;
- Wainwright — _High-Dimensional Statistics_.

***

# Programme architecture and recurring strands

The programme has two layers:

1. **Units 1–24 — core foundation:** scientific Python, optimisation, statistics, classical ML, deep learning, probabilistic ML and inverse problems, with an optional generative-model survey. The existing material in these units remains substantive and should be completed rather than rushed.
2. **Later units — consolidation and production:** an explicit applied-mathematics-to-ML bridge, deeper PyTorch, later JAX, and one substantial scientific-ML/inverse-problems project. Their current numbering ends at 52 for navigation only; it does not imply 52 calendar weeks.

## Essential-path rule

The core is deliberately narrow:

1. scientific Python and reproducible numerical work;
2. numerical linear algebra and optimisation;
3. statistical modelling, uncertainty and evaluation;
4. classical supervised and unsupervised ML;
5. PyTorch, autodiff, training loops, MLPs and CNNs;
6. inverse problems and the classical-to-learned bridge;
7. later, a small amount of JAX for differentiable scientific computing;
8. one substantial scientific-ML/inverse-problems project.

Everything else is subordinate to that path. Attention/transformers require only enough familiarity to understand current ML vocabulary. Generative models, neural operators, physics-informed methods and advanced learned priors are **optional orientations** unless the capstone or a concrete research/job requirement needs them. Optional units do not block progression and should not be studied merely because they are fashionable.

Four strands run throughout the programme.

## 1. Purposeful Python practice

Aim for several coding sessions each week, not one large monthly burst. Maintain an implementation ladder:

```text
linear algebra and simulation
→ optimisation algorithms
→ statistical estimators
→ scikit-learn pipelines
→ PyTorch models and training loops
→ differentiable scientific computing in JAX
→ substantial scientific-ML project
```

Maintain a small **implementation bank** containing tested versions of the core methods. Revisit and improve old code when later concepts expose weaknesses; do not repeatedly start unrelated toy repositories.

### Python sufficiency gates

There is enough Python only if the plan produces independent coding ability. Before beginning the capstone, I should be able to:

- start a clean repository and environment without a tutorial;
- translate an objective, gradient or numerical iteration into array code;
- use NumPy broadcasting and linear algebra confidently;
- diagnose shapes, dtypes, conditioning and numerical instability;
- write functions/modules and basic `pytest` tests rather than relying only on notebook state;
- implement and compare linear/logistic regression, gradient methods, proximal methods, PCA, clustering and a small neural network;
- build a leakage-safe scikit-learn pipeline;
- write a PyTorch `Dataset`, model and training/validation loop from a blank file;
- validate gradients and compare my implementation with trusted libraries;
- profile a bottleneck, vectorise sensible code and reproduce an experiment from a clean run.

If these are not yet routine, pause the content sequence and repeat purposeful exercises. Do not solve a Python-fluency problem by adding more reading.

## 2. Applied mathematics → ML bridge

For each major method, explicitly record:

- the mathematical object and assumptions;
- the finite-dimensional representation and data structures;
- the objective or likelihood;
- the numerical algorithm;
- the library implementation;
- the failure mode revealed by an experiment.

The recurring bridge topics are SVD/low rank, regularisation, sparse recovery, inverse problems, dynamical systems, automatic differentiation, optimisation dynamics and uncertainty.

## 3. Research and community interaction

Do not wait until the end of the programme to join the community.

- Attend roughly **one seminar, meetup, reading group or research talk every two weeks** when practical.
- Ask or write down one serious question after each event.
- Have roughly **one research/practitioner conversation per month** with someone working in ML, scientific ML, optimisation, inverse problems or an adjacent area.
- From Month 4 onward, show work in progress occasionally: a notebook, short write-up, result, question or repository—not a generic request for advice.
- In the project phase, seek at least two rounds of external feedback before declaring the project finished.

Record only the useful outcome and next action in the learning log. Networking activity is not a substitute for technical work.

## 4. Light current-AI reading

Keep one accessible book in progress alongside the technical programme—for example _Why Machines Learn_, _How to Talk to AI_, _The Little Book of Deep Learning_, _AI Snake Oil_ or selected parts of _AI Engineering_. Write a short reflection only when an idea changes the technical roadmap or raises a worthwhile question.

***

# Phase 1 — Scientific Python, data and numerical optimisation

## Week 1 — NumPy, scientific Python and basic project hygiene

### Read

- Scientific Python Lectures: introductory Python, NumPy and plotting sections;
- NumPy Quickstart;
- matplotlib introductory material;
- Python packaging/environment material only as needed.

### Learn

- arrays and shapes;
- indexing and slicing;
- broadcasting;
- vectorisation;
- random sampling;
- basic linear algebra;
- numerical precision;
- plotting;
- functions and modules.

Also make sure I can:

- create and activate a Python environment;
- install packages;
- use Git for commit / branch / push;
- write a very small `pytest` test.

Do not spend substantial time on Python language features unrelated to scientific computation.

### Code

Implement:

- sample mean and covariance;
- Gaussian simulation;
- Monte Carlo integration;
- least-squares regression;
- simple numerical experiments.

For example,

$$
\hat\beta
=
\arg\min_\beta \|X\beta-y\|_2^2.
$$

### Problems

- Explain broadcasting for several array shapes.
- Explain why vectorised code is usually preferable to Python loops.
- Derive the normal equations for least squares.
- Check numerically what happens when the design matrix is poorly conditioned.

### Output

One notebook containing simulations, calculations and plots.

Also save at least two reusable functions in a small module and test them. The purpose is to begin moving from notebook-only work toward maintainable scientific code.

### Test

By the end of the week I should be able to manipulate numerical data without constantly searching for basic Python syntax.

***

## Week 2 — pandas, exploratory data analysis and SQL

### Read

- pandas Getting Started;
- ISLP Ch. 2 selectively.

### Learn

- loading CSV / tabular data;
- indexing and filtering;
- missing values;
- grouping;
- joins / merges;
- categorical variables;
- descriptive statistics;
- plotting distributions;
- correlations;
- outliers;
- basic exploratory data analysis.

### Code

Choose one real dataset.

Perform:

$$
\text{load}
\rightarrow
\text{clean}
\rightarrow
\text{explore}
\rightarrow
\text{visualise}
\rightarrow
\text{summarise}.
$$

### SQL

Learn:

- SELECT;
- WHERE;
- GROUP BY;
- aggregate functions.

### Output

A clean exploratory-data-analysis notebook.

***

## Week 3 — Optimisation from scratch

### Read

Primary:

- Brunton — _Optimization_, Ch. 1–2 selectively.

Deeper reference when useful:

- Nocedal & Wright, Ch. 2 and relevant parts of Ch. 3.

### Understand

Gradient descent:

$$
x_{k+1}=x_k-\alpha_k\nabla f(x_k).
$$

Newton:

$$
x_{k+1}
=
x_k-\nabla^2f(x_k)^{-1}\nabla f(x_k).
$$

Also understand:

- local versus global information;
- fixed versus adaptive step sizes;
- backtracking / Armijo line search;
- conditioning and its effect on convergence;
- why least squares is an optimisation problem.

### Implement myself

- gradient descent;
- fixed learning rate;
- backtracking line search;
- Newton method;
- finite-difference gradient checker.

After the NumPy implementation works, reproduce one quadratic objective in PyTorch and compare:

1. the gradient derived by hand;
2. the finite-difference gradient;
3. the gradient returned by `torch.autograd`.

This is an early introduction to tensors and automatic differentiation, not yet a deep-learning week.

### Test on

- quadratic functions;
- ill-conditioned quadratics;
- Rosenbrock function.

### Problems

- Derive the optimal fixed step for a quadratic when possible.
- Explain the role of the Hessian in Newton's method.
- Relate the condition number of a quadratic to gradient-descent convergence.
- Explain why a line search can be preferable to a fixed learning rate.

### Experiment

Vary the condition number and plot:

- objective value;
- gradient norm;
- iterations.

### Output

`optimisation-from-scratch.ipynb`

***

## Week 4 — Quasi-Newton methods and practical numerical optimisation

### Read

Primary:

- Brunton — _Optimization_, selected gradient-based optimisation material.

Deeper reference:

- Nocedal & Wright, Ch. 6 selectively.

Also use:

- SciPy `optimize` documentation.

### Learn

- Newton versus quasi-Newton;
- secant condition;
- BFGS;
- L-BFGS;
- stopping criteria;
- basic nonlinear constrained optimisation;
- how numerical optimisation appears inside statistical estimation.

I do not need to implement a production-quality BFGS solver from scratch.

### Code

Use SciPy to solve several optimisation problems.

Compare:

- my gradient descent;
- my Newton implementation;
- BFGS;
- L-BFGS.

### Main exercise

Solve regularised logistic regression:

$$
\min_w
-\sum_i
\left[
y_i\log p_i+(1-y_i)\log(1-p_i)
\right]
+
\lambda\|w\|_2^2.
$$

Solve using:

1. my optimisation code;
2. SciPy;
3. scikit-learn.
4. PyTorch autograd with a small explicit optimisation loop.

### SQL

Learn:

- JOIN;
- basic subqueries.

### Output

A short comparison explaining why the optimisation methods behave differently.

***

# Phase 2 — Convex and structured optimisation

## Week 5 — Convexity, constraints, duality and KKT

### Read

Primary:

- Brunton — _Optimization_, Ch. 1 and Ch. 6 selectively.

Deeper reference:

- Boyd & Vandenberghe selectively on convex sets/functions, convex programmes, duality and KKT.

### Learn

- recognising convexity;
- first-order convexity conditions;
- strict / strong convexity;
- linear and quadratic programmes;
- constrained least squares;
- regularised estimation;
- Lagrangian duality;
- weak and strong duality;
- Slater's condition;
- complementary slackness;
- KKT conditions;
- multipliers as sensitivity information.

For

$$
\min_x f(x)
\quad
\text{s.t.}
\quad
g_i(x)\le 0,
\qquad
h_j(x)=0,
$$

understand

$$
L(x,\lambda,\nu)
=
f(x)
+
\sum_i \lambda_i g_i(x)
+
\sum_j \nu_j h_j(x).
$$

### Code

Use CVXPY to formulate and solve:

- least squares;
- constrained least squares;
- ridge regression;
- a small linear programme;
- a small quadratic programme.

Inspect dual variables for constrained examples.

### Problems

- Prove convexity of several common losses and regularisers.
- Determine whether given optimisation problems are convex.
- Derive the dual and KKT conditions for several simple problems.
- Interpret a multiplier as sensitivity information.
- Compare analytic and CVXPY solutions where possible.

### Output

`convex-duality-kkt.ipynb`

***

## Week 6 — Proximal and stochastic optimisation

### Read

Primary:

- Brunton — _Optimization_, Ch. 5 selectively;
- selected parts of Ch. 10 for stochastic optimisation and ML connections.

Use a concise proximal-gradient reference when needed.

### Learn

- projected gradient;
- proximal operators;
- proximal gradient;
- ISTA;
- FISTA conceptually;
- stochastic gradient;
- mini-batch stochastic optimisation;
- the distinction between smooth, nonsmooth and stochastic objectives.

For lasso,

$$
\min_\beta
\frac12\|X\beta-y\|_2^2
+
\lambda\|\beta\|_1,
$$

understand

$$
\beta^{k+1}
=
\operatorname{soft}_{\eta\lambda}
\left(
\beta^k-\eta X^\top(X\beta^k-y)
\right).
$$

### Code

Implement:

- projection onto a simple convex set;
- proximal gradient for lasso;
- SGD for a simple regression/classification problem.

Compare proximal gradient against a library implementation.

### Problems

- Derive the proximal map of the $\ell^1$ norm.
- Explain why the lasso objective is not differentiable but remains tractable.
- Compare deterministic and stochastic gradients.
- Explain what changes when gradients are estimated from mini-batches.

### Output

`proximal-and-stochastic-optimisation.ipynb`

***

## Week 7 — Statistical inference and uncertainty

### Read

Primary conceptual companion:

- Spiegelhalter — _The Art of Statistics_, selected relevant chapters.

Practical supplement:

- Bruce, Bruce & Gedeck — selected material on sampling, bootstrap, confidence intervals, permutation tests and effect sizes.

Use simulation whenever possible rather than treating this as a formula-memorisation week.

### Learn

- population, sample, estimand and estimator;
- sampling variability;
- sampling distributions;
- bias and variance of estimators;
- standard errors;
- confidence intervals;
- bootstrap;
- permutation tests;
- null hypotheses and $p$-values;
- statistical significance versus practical significance;
- effect sizes;
- multiple comparisons conceptually;
- A/B-test logic at a basic level;
- why uncertainty in a model-performance difference matters.

The objective is to understand **what repeated sampling is doing** and what inferential statements do and do not mean.

Do not study hierarchical Bayes or MCMC here.

### Code

Use simulation and resampling to investigate:

- the sampling distribution of a mean or regression coefficient;
- bias and variance of an estimator;
- bootstrap confidence intervals;
- differences between groups;
- permutation testing;
- uncertainty in a model-performance difference.

### Problems

- Explain what a confidence interval does and does not mean.
- Explain the logic of a permutation test.
- Distinguish statistical significance from practical relevance.
- Construct an example where a tiny effect is statistically significant.
- Explain why repeated model comparison can create false discoveries.
- Explain why a point estimate without an uncertainty assessment can be misleading.

### Output

`statistical-inference-and-uncertainty.ipynb`

***

# Phase 3 — Statistical learning core

## Week 8 — Linear regression and statistical modelling

### Read

Primary:

- ISLP Ch. 2–3.

Companions:

- Gelman, Hill & Vehtari selectively;
- Brunton — _Optimization_, Ch. 4 selectively for the least-squares/optimisation viewpoint.

### Understand

- prediction versus inference;
- description versus explanation;
- training versus test error;
- bias–variance;
- least squares;
- probabilistic interpretation;
- maximum likelihood;
- interactions;
- nonlinear basis expansions;
- transformations;
- residual diagnostics;
- heteroskedasticity;
- influential observations and leverage conceptually;
- model misspecification;
- what assumptions are structural and what assumptions are merely convenient.

### Bayesian companion

Introduce Bayes using the regression setting already understood.

Understand

$$
p(\theta\mid y)
\propto
p(y\mid\theta)p(\theta),
$$

and distinguish:

- likelihood;
- prior;
- posterior;
- posterior predictive distribution.

For Gaussian linear regression, understand conceptually how a Gaussian prior on the coefficients relates to regularisation.

Do not study general Bayesian computation yet.

### Code

Fit regression using:

1. linear algebra;
2. numerical optimisation;
3. scikit-learn.

Use simulated data where the true model is known.

Always establish a trivial baseline before fitting the interesting model.

### Experiment

Vary:

- noise;
- number of predictors;
- model complexity;
- degree of misspecification.

### Problems

- Derive OLS.
- Derive OLS as Gaussian maximum likelihood.
- Analyse bias/variance in a simple example.
- Explain what residual diagnostics can and cannot show.
- Construct an example where a linear mean model is reasonable but constant variance is not.
- Explain how an interaction changes the interpretation of a regression coefficient.

### Output

One notebook plus a concise concept note on bias–variance.

***

## Week 9 — Classification, GLMs and generative versus discriminative models

### Read

- ISLP Ch. 4;
- selected material on exponential families / GLMs.

### Learn

- logistic regression;
- log-odds;
- maximum likelihood;
- exponential-family / GLM idea;
- link functions;
- binomial models;
- Poisson models for counts;
- offsets conceptually;
- overdispersion conceptually;
- softmax regression conceptually;
- Bayes classifier;
- LDA;
- QDA;
- Naive Bayes conceptually;
- discriminative versus generative modelling.

The modelling question is not only "which algorithm should I fit?" but also:

- what is random?
- what is conditioned on?
- what likelihood is plausible for the outcome?
- what does the link function mean?
- are observations plausibly independent?

Understand the distinction between

$$
p(y\mid x)
$$

and modelling

$$
p(x\mid y)p(y).
$$

### Classification metrics

Understand what is measured by:

- accuracy;
- precision;
- recall / sensitivity;
- specificity;
- ROC-AUC;
- PR-AUC;
- log loss.

Understand why class imbalance and asymmetric costs can make accuracy a poor objective, and why a decision threshold is not automatically $0.5$.

### Bayesian companion

Use one small model to make Bayesian updating concrete:

$$
Y\mid\theta\sim\operatorname{Binomial}(n,\theta),
\qquad
\theta\sim\operatorname{Beta}(a,b).
$$

Then

$$
\theta\mid Y
\sim
\operatorname{Beta}(a+Y,b+n-Y).
$$

The point is not to memorise conjugate families. Understand:

- what information is encoded in the prior;
- what information comes from the data;
- how sample size changes their relative influence;
- what a posterior interval means;
- how to form a posterior predictive probability.

Introduce Bayesian logistic regression conceptually, but do not study MCMC here.

### Code

- implement binary logistic regression with NumPy;
- compare with scikit-learn;
- fit LDA / QDA;
- compare decision boundaries on synthetic data;
- compare several classification metrics on an imbalanced example.

Always establish a simple baseline.

### Problems

- Derive the logistic log-likelihood.
- Derive its gradient.
- Write down a Poisson GLM and explain the role of the log link.
- Give an example where overdispersion would make a plain Poisson model questionable.
- Explain why Gaussian class-conditional models yield linear or quadratic boundaries.
- Explain the modelling assumptions behind LDA and QDA.
- Give an example where ROC-AUC and operational usefulness tell different stories.

### Output

A classification notebook with proper evaluation.

***

## Week 10 — Validation, regularisation, calibration and leakage

### Read

ISLP:

- Ch. 5;
- Ch. 6.

### Learn carefully

- train / validation / test;
- cross-validation;
- bootstrap intuition;
- ridge;
- lasso;
- elastic net conceptually;
- hyperparameters;
- model selection;
- preprocessing pipelines;
- data leakage;
- nested cross-validation conceptually;
- probability calibration;
- proper scoring rules at a basic level;
- sensitivity analysis;
- comparing a richer model against a simpler baseline;
- distinguishing in-sample fit from out-of-sample performance;
- recognising when several reasonable modelling choices give materially different conclusions.

### Metrics

For regression, understand:

- MAE;
- MSE / RMSE;
- $R^2$;
- why the metric should reflect the actual loss or scientific question.

For probabilistic classification, understand:

- calibration curves;
- log loss;
- Brier score;
- threshold-dependent versus threshold-free metrics.

### Code

Compare:

$$
\text{OLS}
\quad\text{vs}\quad
\text{ridge}
\quad\text{vs}\quad
\text{lasso}.
$$

Use scikit-learn pipelines.

For classification compare:

- a trivial baseline;
- raw predicted probabilities;
- calibration curve;
- log loss;
- Brier score;
- threshold-dependent metrics.

### Important

Understand why this is wrong:

1. preprocess the full dataset;
2. cross-validate afterwards.

### SQL

Learn:

- window functions.

This completes the essential SQL syllabus.

### Output

A leakage-safe model-selection pipeline.

***

## Week 11 — Support vector machines and kernels

### Learn

- separating hyperplanes;
- margin;
- hard-margin SVM;
- soft-margin SVM;
- regularisation parameter $C$;
- primal and dual viewpoints;
- support vectors;
- kernel trick;
- positive semidefinite kernels;
- linear, polynomial and RBF kernels.

Understand

$$
K(x,x')
=
\langle\phi(x),\phi(x')\rangle
$$

as implicit feature-space computation.

### Problems

- derive the hard-margin SVM primal;
- derive or carefully follow the dual derivation;
- use complementary slackness to explain support vectors;
- explain qualitatively how $C$ changes the solution;
- explain what changing the RBF bandwidth does.

### Code

Use scikit-learn:

- linear SVM;
- RBF SVM.

Visualise decision boundaries on synthetic 2D data.

### Output

`sVM-kernels.ipynb`

***

## Week 12 — Trees, ensembles and boosting

### Read

ISLP Ch. 8.

### Learn

- recursive partitioning;
- classification / regression trees;
- impurity measures;
- pruning conceptually;
- bagging;
- random forests;
- gradient boosting;
- XGBoost conceptually.

Do not implement a full random forest from scratch.

### Code

On one dataset compare:

- a trivial baseline;
- linear/logistic baseline;
- random forest;
- gradient boosting.

Use the same cross-validation framework.

### Ask

- Is the improvement real?
- How sensitive is it to the split?
- Does the complex model actually help?
- Is the model calibrated?
- What trade-off is being made between interpretability and predictive power?

### Output

A clean model-comparison notebook.

***

## Week 13 — Integrated tabular data science and interpretation

This week still contains new learning; it is not merely portfolio polishing.

### Learn

- feature preprocessing in heterogeneous tabular data;
- `ColumnTransformer`;
- missing-data strategies;
- categorical encoding;
- permutation importance;
- partial dependence conceptually;
- model diagnostics;
- reproducible project structure;
- basic testing of data / model code.

### Build

Use one real dataset.

Required workflow:

$$
\text{raw data}
\rightarrow
\text{cleaning}
\rightarrow
\text{EDA}
\rightarrow
\text{baseline}
\rightarrow
\text{pipeline}
\rightarrow
\text{CV}
\rightarrow
\text{final test}
\rightarrow
\text{interpretation}.
$$

Include:

- a simple baseline;
- 2–3 sensible models;
- cross-validation;
- held-out evaluation;
- uncertainty across folds/splits;
- calibration if probabilities are predicted;
- model interpretation;
- limitations.

### Project structure

```text
project/
    README.md
    data/
    notebooks/
    src/
    tests/
    results/
```

Move reusable code out of notebooks.

### Output

One polished, reproducible data-science project.

Do not create several portfolio projects.

***

# Phase 4 — Bayesian modelling, statistical depth and unsupervised learning

## Week 14 — Bayesian modelling, partial pooling and model checking

### Read

Primary:

- McElreath — _Statistical Rethinking_, selected material on generative modelling, priors, posterior prediction and multilevel models.

Companions:

- Gelman, Hill & Vehtari — selected sections on model checking and partial pooling;
- Brunton — _Optimization_, Ch. 7 selectively for the optimisation/Bayesian bridge.

### Learn

- generative modelling viewpoint;
- prior, likelihood and posterior;
- weakly informative priors;
- prior predictive distributions;
- posterior distributions;
- posterior predictive distributions;
- credible intervals;
- MAP versus posterior mean versus full posterior;
- posterior predictive checking;
- simulation-based model checking;
- hierarchical models;
- complete pooling, no pooling and partial pooling;
- shrinkage as information sharing across related groups;
- why model checking is different from model selection;
- MCMC at a high conceptual level: what posterior sampling is trying to approximate.

The key modelling habit is:

> Write down the data-generating story, simulate from the prior/model, fit the model, simulate from the fitted model, and ask whether it reproduces the features of the observed data that matter.

### Code

Use a modern Bayesian library such as PyMC or Stan for one small example.

Prefer a hierarchical example with several groups and unequal sample sizes.

Compare:

- separate group estimates;
- complete pooling;
- partial pooling.

Inspect:

- posterior summaries;
- diagnostics at a basic level;
- posterior predictive simulations.

### Problems

- Explain the difference between likelihood and posterior.
- Explain the difference between a confidence interval and a credible interval.
- Explain prior predictive versus posterior predictive distributions.
- Explain why a weakly informative prior can regularise an unstable model.
- Explain why partial pooling can outperform both complete pooling and fully separate estimates.
- Explain why posterior predictive checks do not prove that a model is true.
- Explain at a high level what posterior sampling is approximating.

### Output

`bayesian-modelling-and-model-checking.ipynb`

***

## Week 15 — Statistical learning theory: orientation

This is an **orientation week**. Do not turn it into a proof-heavy learning-theory course.


### Read

Selected CS229 learning-theory notes or equivalent concise material.

### Learn

- empirical risk;
- population risk;
- generalisation;
- hypothesis classes;
- overfitting;
- capacity;
- concentration intuition;
- VC dimension;
- uniform convergence conceptually;
- regularisation as capacity control;
- train/test generalisation gap.

Core objects:

$$
\hat R(f)
=
\frac1n\sum_{i=1}^n
\ell(f(x_i),y_i),
$$

and

$$
R(f)
=
\mathbb E[\ell(f(X),Y)].
$$

### Goal

Understand why empirical performance can tell us anything about unseen data.

### Problems

Focus on reasoning rather than technical proof machinery. Do not spend the week proving general VC or uniform-convergence theorems:

- empirical versus population risk;
- examples of high- and low-capacity classes;
- simple VC-dimension examples;
- why validation itself can be overfit.

### Output

One concise concept note on generalisation.

***

## Week 16 — PCA, dimensionality reduction and clustering

### Read

ISLP Ch. 12 selectively.

### Learn

- PCA;
- SVD;
- low-rank approximation;
- explained variance;
- scaling;
- $k$-means;
- hierarchical clustering;
- distances;
- limitations of unsupervised interpretation.

Understand PCA as both:

$$
\max_{\|v\|=1}
\operatorname{Var}(Xv),
$$

and

$$
\min_{\operatorname{rank}(Y)\le k}
\|X-Y\|_F^2.
$$

### Code

Implement PCA via SVD.

Compare with scikit-learn.

Apply PCA and clustering to real data.

### Experiment

Change feature scaling and distance choices and observe how the solution changes.

### Output

A dimensionality-reduction / clustering notebook.

***

## Week 17 — Latent-variable models and EM

### Read

Murphy selectively.

Use McElreath selectively if a more intuitive treatment of priors, posterior prediction, model checking or hierarchical modelling is useful.

### Learn

- latent variables;
- Gaussian mixture models;
- mixture likelihood;
- posterior responsibilities;
- expectation-maximisation;
- factor analysis conceptually.

For a Gaussian mixture:

$$
p(x)
=
\sum_{k=1}^{K}
\pi_k
\mathcal N(x\mid \mu_k,\Sigma_k).
$$

Understand EM as alternating between:

- estimating latent responsibilities;
- updating model parameters.

### Bayesian connection

Interpret

$$
p(z_i=k\mid x_i,\theta)
$$

as a posterior probability for a latent variable.

Understand the distinction between:

- EM, which usually estimates model parameters by optimisation;
- full Bayesian modelling, which also places distributions on unknown parameters and propagates that uncertainty.

Do not turn this week into Bayesian mixture modelling.

### Code

Implement the core E and M steps for a simple Gaussian mixture.

Compare with scikit-learn's `GaussianMixture`.

### Problems

- Explain why direct optimisation of the mixture likelihood is awkward.
- Derive the responsibility formula.
- Explain the difference between $k$-means and a Gaussian mixture model.
- Explain what makes a variable "latent".

### Output

`gmm-em.ipynb`

***

# Phase 5 — Deep learning

## Week 18 — Neural networks, backpropagation and PyTorch

### Read

- Prince selectively;
- official PyTorch beginner tutorials;
- Brunton — _Optimization_, Ch. 10 selectively for automatic differentiation / backpropagation as optimisation infrastructure.

### Learn

- MLPs;
- affine layers;
- activation functions;
- losses;
- computation graphs;
- chain rule;
- backpropagation;
- reverse-mode automatic differentiation;
- `Dataset`;
- `DataLoader`;
- `nn.Module`;
- training loops.

### First

Implement a tiny neural network in NumPy.

### Then

Implement the same model in PyTorch.

### Understand

What

```python
loss.backward()
```

actually computes.

### Problems

- derive backpropagation through a two-layer network;
- explain reverse-mode AD;
- distinguish parameters, activations and gradients.

### Output

A small PyTorch regression or classification model.

***

## Week 19 — Optimising neural networks and generalisation

### Read

- Prince selectively on optimisation and regularisation;
- Brunton — _Optimization_, Ch. 10 selectively.

### Learn

- SGD;
- mini-batch SGD;
- momentum;
- Adam;
- initialization;
- learning rates;
- learning-rate schedules;
- batch normalization;
- weight decay;
- dropout;
- early stopping.

### Experiment

Train the same model with:

- SGD;
- SGD + momentum;
- Adam.

Vary:

- learning rate;
- batch size;
- weight decay.

Plot:

$$
L(\theta_k)
$$

and validation performance.

### Goal

Connect numerical optimisation to neural-network training instead of treating the optimiser as a black box.

### Output

One controlled neural-network optimisation experiment.

***

## Week 20 — Representation learning and convolutional networks

### Learn

- representation learning;
- convolution;
- kernels / filters;
- channels;
- receptive fields;
- pooling;
- residual connections conceptually;
- transfer learning conceptually.

### Code

Train a small CNN on a standard dataset.

Do not optimise for benchmark performance.

Understand the pipeline:

$$
\text{data}
\rightarrow
\text{representation}
\rightarrow
\text{network}
\rightarrow
\text{loss}
\rightarrow
\text{backprop}
\rightarrow
\text{validation}.
$$

### Output

A CNN experiment with training and validation curves.

***

## Week 21 — Embeddings and attention: essential orientation

Keep this short. The required outcome is current-ML literacy and confidence with tensor dimensions, not transformer specialisation.

### Read

- Prince selectively on attention / transformers;
- a concise PyTorch transformer tutorial when useful.

### Learn

- discrete tokens / categories as embeddings;
- sequence representations;
- why recurrence was historically used;
- RNN/LSTM idea conceptually;
- limitations of long-range recurrence;
- queries, keys and values;
- scaled dot-product self-attention;
- multi-head attention;
- positional information;
- feed-forward blocks;
- residual connections;
- layer normalization;
- encoder versus decoder;
- causal masking;
- pretraining and fine-tuning conceptually.

The objective is not to master RNNs or transformer variants. It is to understand the computational objects well enough to read a contemporary ML paper.

### Understand

Scaled dot-product attention:

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V.
$$

Understand the dimensions and interpretation of:

$$
Q,\quad K,\quad V.
$$

### Code

1. Implement a minimal attention operation in PyTorch.
2. **Optional:** use PyTorch components to construct or run one very small transformer example if sequence models are relevant to a role or project.

Do not:

- train a large language model;
- memorise transformer variants;
- turn this into an LLM engineering project.

### Problems

- trace tensor dimensions through one attention/transformer block;
- explain causal masking;
- explain why multi-head attention is useful conceptually;
- distinguish training objective from architecture;
- explain what positional information is doing.

### Output

One concise attention notebook. The transformer extension is not required for the essential path.

***

# Phase 6 — Probabilistic prediction, inverse problems and an optional generative survey

## Week 22 — Bayesian linear regression and Gaussian processes

### Read

Primary:

- Murphy selectively.

Companions:

- McElreath when a more intuitive Bayesian treatment helps;
- Brunton — _Optimization_, Ch. 7 selectively.

### Learn

- Bayesian linear regression;
- prior and posterior over parameters;
- posterior predictive distribution;
- Bayesian regularisation and its connection to penalised optimisation;
- kernels as covariance functions;
- Gaussian-process prior;

$$
f\sim\mathcal{GP}(m,K);
$$

- conditioning a multivariate Gaussian;
- GP regression;
- predictive uncertainty;
- relationship between kernels and Gaussian processes;
- the relation between kernel methods from Week 11 and GP covariance functions.

Bayesian workflow basics were already introduced in Week 14. Do not repeat a general Bayes course here.

### Code

- implement a small Bayesian linear-regression example;
- derive the Gaussian conditioning formula;
- use a GP library for a small regression problem;
- vary kernel hyperparameters and inspect the effect on predictions and uncertainty.

### Problems

- derive the posterior in Bayesian linear regression for a Gaussian prior/noise model;
- derive or carefully follow the GP predictive mean and covariance;
- explain what the kernel controls;
- explain the difference between parameter uncertainty and predictive uncertainty;
- explain how a Gaussian prior can act as regularisation;
- connect an RBF kernel used in an SVM to an RBF covariance kernel used in a GP.

### Output

`bayesian-regression-and-gp.ipynb`

***

## Week 23 — Inverse problems × machine learning

This is a bridge week between my existing inverse-problems background and the ML material in this programme.

### Read

Primary:

- Brunton — _Optimization_, Ch. 8.

Companions, selectively:

- Sanz-Alonso, Stuart & Taeb — _Inverse Problems and Data Assimilation_;
- Brunton & Kutz — selected material on sparsity / compressed sensing;
- Hansen — selected numerical inverse-problem material when useful.

### Learn

Start from

$$
y = A x + \varepsilon
$$

and connect the following viewpoints:

1. **classical regularisation**
   \[
   \min_x \|Ax-y\|_2^2+\lambda R(x);
   \]

2. **Tikhonov / quadratic priors**;

3. **sparse regularisation**
   \[
   R(x)=\|x\|_1;
   \]

4. **Bayesian inverse problems**
   \[
   p(x\mid y)\propto p(y\mid x)p(x);
   \]

5. **MAP estimation as regularised optimisation**;

6. **learned priors / learned regularisers**, conceptually;

7. **plug-and-play / denoiser-based methods**, conceptually;

8. **unrolled optimisation**, conceptually;

9. the distinction between a model-based inverse method and a purely learned input-output reconstruction.

The goal is not to master every learned inverse-problem method. It is to see exactly where modern ML can enter a mathematical inverse problem.

### Code

Use one small inverse problem, preferably deconvolution or image deblurring.

Implement or compare:

- naive inversion where meaningful;
- Tikhonov regularisation;
- $\ell^1$ / sparse regularisation;
- a Bayesian/MAP interpretation of at least one of the above.

Then inspect one learned or unrolled reconstruction architecture at a conceptual/code-reading level.

Optional if time permits:

- build a tiny unrolled gradient/proximal iteration with one or two learned parameters.

### Experiment

Vary:

- noise level;
- regularisation parameter;
- conditioning of the forward operator.

Compare:

- reconstruction error;
- stability;
- visual/structural behaviour where relevant.

### Problems

- Explain why the inverse problem is ill-conditioned or ill-posed.
- Derive the Tikhonov solution in the linear-quadratic case.
- Explain the connection between a quadratic penalty and a Gaussian prior.
- Explain how an $\ell^1$ prior/penalty changes the preferred solutions.
- Explain what information a learned regulariser can introduce that is not contained in the forward operator.
- Explain one advantage and one danger of unrolling an optimisation algorithm.

### Output

`inverse-problems-and-ml.ipynb`

***
## Optional Unit 24 — Generative-modelling survey: latent variables, flows, diffusion and flow matching

This is an **optional orientation**, not part of the essential path. Do it only if generative priors, optimal-transport connections or a concrete research direction make it useful. Otherwise read the short comparison at a conceptual level and continue to Phase 7.

### Read

Use Prince / Murphy selectively for the probabilistic background, then one concise modern tutorial or paper for flow matching if needed.

### Learn

Understand the high-level distinctions between:

- autoencoders;
- variational autoencoders;
- autoregressive models conceptually;
- normalising flows;
- diffusion / score-based models;
- flow matching.

For a VAE, understand the ELBO:

$$
\log p_\theta(x)
\ge
\mathbb E_{q_\phi(z\mid x)}
[\log p_\theta(x\mid z)]
-
D_{\mathrm{KL}}
\big(
q_\phi(z\mid x)\|p(z)
\big).
$$

For normalising flows, understand conceptually:

- invertible maps;
- pushforwards;
- change of variables;
- Jacobian determinants.

For diffusion / score models, understand conceptually:

- forward noising;
- learning to reverse the corruption;
- score functions;
- the relation between stochastic dynamics and generative modelling.

For flow matching, understand conceptually:

- a time-dependent velocity field;
- transporting a simple reference distribution to a target distribution;
- the ODE / continuity-equation viewpoint;
- why this is especially close to optimal transport and dynamical modelling.

### Optional code

Choose **one**:

1. a small VAE in PyTorch; or
2. preferably, a toy 2D flow-matching example transporting a simple distribution to a nontrivial target.

Do not attempt a serious diffusion-model implementation in this core programme.

### Problems

- Explain the role of the latent variable in a VAE.
- Explain why an invertible flow requires a change-of-variables correction.
- Explain at a high level what a score function represents.
- Explain the difference between diffusion-style stochastic dynamics and flow-matching ODE dynamics.
- Identify the mathematical objects that connect flow matching to transport / continuity equations.

### Goal

If I complete this optional unit, be able to recognise the major modern generative-model families and identify which mathematics would be needed to specialise further.

### Output

Optional: a short generative-model notebook plus a one-page comparison of VAE, flows, diffusion/score methods and flow matching.

***

# Phase 7 — Applied-mathematics-to-ML consolidation

Units 25–28 consolidate the first half of the programme. They should reveal weak points, convert notebook knowledge into reusable code and make the bridge from applied mathematics to ML explicit. Do not add new topics merely to fill time.

## Unit 25 — Linear algebra for learning: SVD, conditioning and low rank

### Read

- Strang, MIT 18.065 / _Linear Algebra and Learning from Data_, selected material on least squares, SVD, low rank and covariance;
- Brunton & Kutz, corresponding SVD / low-rank sections.

### Code

Build one notebook and one tested module that:

- compare normal equations, QR and SVD for least squares;
- vary conditioning and measurement noise;
- implement truncated SVD;
- connect the SVD to PCA and low-rank approximation;
- compare with NumPy / SciPy implementations.

### Output

`linear-algebra-for-learning/` with tests, plots and a short note explaining when the mathematically equivalent formulations behave differently numerically.

## Unit 26 — Sparsity, data-driven models and dynamical systems

### Read

- Brunton & Kutz selectively on sparse regression, compressed sensing, DMD and data-driven dynamical systems;
- revisit the proximal methods and inverse-problem material from Weeks 6 and 23.

### Code

Choose one coherent experiment:

1. sparse signal recovery with ISTA/FISTA and a library baseline; or
2. DMD on a simple dynamical system, including sensitivity to noise and truncation.

If time permits, add the other as a smaller exercise. The purpose is to see optimisation and linear algebra create a learned/data-driven model.

### Output

A reproducible experiment with a clearly stated data-generating process, metric, failure case and interpretation.

## Unit 27 — CS229 synthesis and alternative explanations

### Read / solve

- select one CS229 problem set or a coherent group of exercises spanning supervised learning, kernels or latent-variable models;
- use Weinberger's CS4780 material only for topics where a second derivation or exercise adds something genuinely different.

### Code

Choose two earlier methods and implement them again from a blank file without copying old code. Then compare the new version against:

- the original implementation;
- a library implementation;
- a deliberately difficult dataset or pathological parameter regime.

### Output

A short “what I can now derive and implement unaided” audit. List specific weaknesses to repair; do not respond by adding another general textbook.

## Unit 28 — Scientific-Python software consolidation

### Work

Refactor the strongest implementations accumulated so far into a small, coherent package or collection:

- clear functions and interfaces;
- shape/type expectations;
- tests for known cases and gradients;
- deterministic seeds where appropriate;
- configuration separated from results;
- concise READMEs;
- environment/dependency file;
- no hidden notebook state.

Profile one numerical bottleneck and improve it through vectorisation or a better algorithm. Do not pursue premature micro-optimisation.

### Output

Version `0.1` of the implementation bank plus a retrospective identifying the best candidate inverse problem for the capstone.

***

# Phase 8 — PyTorch in depth

Units 29–36 turn early exposure and Weeks 18–21 into practical fluency. Reuse earlier mathematical problems so that framework learning does not obscure the science.

## Unit 29 — Autograd as computational mathematics

### Work

- trace computation graphs and leaf/non-leaf tensors;
- compare forward calculations and gradients in NumPy and PyTorch;
- use finite differences and directional derivatives to test gradients;
- compute Jacobian-vector and vector-Jacobian products conceptually and in code;
- investigate one silent gradient error caused by detaching, mutation or an incorrect reduction.

### Output

An `autograd-lab` containing gradient tests for least squares, logistic regression and one nonlinear inverse objective.

## Unit 30 — Reliable training loops and experiment structure

### Work

Build a training loop without a high-level trainer. Include:

- `Dataset` / `DataLoader`;
- train/validation/test separation;
- metrics accumulated correctly;
- optimizer and scheduler configuration;
- checkpointing and reproducible seeds;
- early stopping chosen using validation data only;
- CPU/GPU device handling without device-specific logic leaking everywhere;
- small automated tests for shapes, overfitting a tiny batch and checkpoint reload.

### Output

A reusable small-project template and one model trained through it.

## Unit 31 — From linear models to multilayer networks

### Work

Fit the same regression or classification problem using:

1. a closed-form or classical baseline;
2. scikit-learn;
3. a linear PyTorch model;
4. an MLP.

Study feature scaling, initialization, capacity, optimisation and overfitting. The goal is to understand when the neural model adds value and when it merely adds variance and complexity.

### Output

A controlled comparison table and learning curves, with a written conclusion tied to evidence.

## Unit 32 — Imaging and convolutional inductive bias

### Work

- deepen the Week 20 CNN experiment;
- visualise receptive fields or learned filters where useful;
- compare an MLP and CNN under matched evaluation;
- introduce a simple corruption/noise process related to an inverse problem;
- test whether augmentation or an architectural prior improves robustness.

### Output

An imaging experiment that begins to inform the capstone architecture and evaluation design.

## Unit 33 — Probabilistic predictions and uncertainty in PyTorch

### Work

- implement Gaussian regression with learned mean and variance or another appropriate likelihood;
- distinguish aleatoric from epistemic uncertainty;
- assess calibration and coverage, not only point error;
- compare at least one simple uncertainty approximation or ensemble against a deterministic model;
- identify where uncertainty claims are not justified.

### Output

A concise uncertainty report with calibration/coverage plots and limitations.

## Optional Unit 34 — Attention and transformers from components

### Work

Do this only if sequence modelling becomes relevant. Extend Week 21 by building a small attention block and transformer block from basic PyTorch components. Test tensor shapes, causal masking and padding behaviour. Train only on a small synthetic or modest real task where the result can be diagnosed.

### Output

One tested implementation and a dimension-by-dimension explanation. Do not begin a large LLM project.

## Optional Unit 35 — Generative models connected to inverse problems

### Work

Do this only if the capstone genuinely needs a learned generative prior. Revisit optional Unit 24 and select one modest model—VAE, normalising flow or 2D flow matching. Focus on:

- objective and probabilistic assumptions;
- data pipeline;
- training stability;
- sample diagnostics;
- how the model could act as a prior or regulariser in an inverse problem;
- why that use may fail under distribution shift.

### Output

A small reproducible model plus a two-page technical note connecting it to the planned capstone. It need not become part of the capstone.

## Unit 36 — PyTorch mini-project and code review

### Work

Choose one prior experiment and bring it to portfolio/research-code quality:

- rerunnable command or notebook;
- tests and documented assumptions;
- saved configuration and results;
- baseline comparison;
- failure analysis;
- concise figures;
- README that explains the mathematical problem and the evidence.

Ask one technically capable person to review either the scientific claim or the code. Record what changed because of the review.

### Output

A finished PyTorch mini-project and a clear list of practices to carry into the capstone.

***

# Phase 9 — JAX and differentiable scientific computing

JAX is introduced only after PyTorch is comfortable. The aim is not framework collecting; it is to understand transformations that are especially useful in optimisation and scientific computing.

## Unit 37 — JAX foundations and program transformations

### Learn and code

- JAX arrays and functional update style;
- pseudorandom keys;
- `grad` / `value_and_grad`;
- `jit`;
- `vmap`;
- pytrees;
- tracing, static shapes and common recompilation pitfalls.

Port two small NumPy/PyTorch objectives from earlier weeks. Compare values, gradients, batching behaviour and runtime only after correct warm-up and synchronization.

### Output

`jax-foundations/` with equivalence tests and a note on when JAX changes how the program must be written.

## Unit 38 — Differentiating through a numerical model

### Work

Build a small parameter-estimation problem for an ODE, discretised PDE or iterative inverse solver. Differentiate an observable or reconstruction loss with respect to model parameters. Check derivatives numerically and investigate stability or identifiability.

### Output

A differentiable-scientific-computing notebook that states the model, discretisation, objective and gradient-validation method.

## Unit 39 — Scientific ML and operator learning orientation

### Read

Use one careful tutorial/review and selected Brunton–Kutz material to understand:

- physics-informed losses;
- surrogate modelling;
- neural operators;
- learned time-steppers;
- hybrid model/data approaches;
- discretisation dependence and generalisation across resolutions;
- common evaluation failures.

### Code

Run one deliberately small example: a surrogate for a parameter-to-solution map, a learned time-stepper, or a physics-informed approximation. Compare it with a numerical baseline and vary a scientifically relevant parameter.

### Output

A one-page decision memo: which scientific-ML idea, if any, belongs in the capstone, and which ideas are being excluded.

## Unit 40 — Capstone design and preregistered evaluation

### Choose the project

Preferred form:

> **Classical versus learned reconstruction for a controlled inverse problem.**

Good candidates include deblurring, limited-angle tomography, compressed sensing or a modest PDE parameter-recovery problem. Prefer a problem with a trustworthy simulator, manageable data and classical methods I understand well.

### Write before training

- forward model and data-generating process;
- train/validation/test split, including out-of-distribution tests if meaningful;
- classical baselines;
- learned baseline;
- one hybrid method, such as an unrolled method or learned regulariser;
- primary and secondary metrics;
- uncertainty/noise conditions;
- ablations;
- compute budget and stopping rule;
- hypotheses and plausible failure modes.

### Output

A two-to-four-page project specification, repository skeleton, minimal data pipeline and one end-to-end smoke test.

***

# Phase 10 — Substantial scientific-ML / inverse-problems project

Units 41–50 are one project, not ten disconnected weekly exercises. Adjust the pacing if experiments require longer, but preserve the order: trustworthy baselines first, learned complexity second, evaluation and reproducibility before presentation.

## Unit 41 — Simulator, data provenance and splits

- implement or validate the forward model;
- generate or acquire data with documented provenance and licensing;
- define noise and parameter distributions;
- create leakage-safe splits;
- add sanity checks and visualisations;
- freeze a small pilot dataset for fast tests.

**Output:** validated data pipeline and data card.

## Unit 42 — Classical baselines

- implement naive inversion where meaningful;
- implement Tikhonov and/or sparse regularisation;
- tune using validation data only;
- measure runtime, reconstruction error and stability;
- verify results on cases with known solutions.

**Output:** credible classical benchmark, not a deliberately weak baseline.

## Unit 43 — Evaluation harness and experiment tracking

- centralise metrics, plots and configuration;
- test deterministic reruns within realistic limits;
- define aggregate and per-regime reporting;
- include uncertainty across samples/seeds where appropriate;
- prevent test-set feedback from entering model development.

**Output:** one command or clearly documented workflow that reproduces the baseline table.

## Unit 44 — Learned end-to-end baseline

- implement the simplest defensible learned reconstruction model;
- verify it can overfit a tiny sample;
- establish training curves and checkpoint logic;
- compare with the classical baseline under the predeclared metrics;
- diagnose obvious shortcut learning or leakage.

**Output:** first learned baseline and an honest go/no-go assessment.

## Unit 45 — Hybrid or unrolled method

- implement one method that combines the forward model with learning;
- make every iteration/layer and learnable quantity explicit;
- compare parameter count, compute and data needs with the end-to-end model;
- test whether the model actually uses the known physics/operator.

**Output:** working hybrid method with unit and gradient tests.

## Unit 46 — Training and controlled tuning

- run a small, predeclared hyperparameter search;
- use validation data for decisions;
- keep compute and comparison budgets reasonably fair;
- record failed runs and numerical instabilities;
- stop adding features unless a specific failure motivates them.

**Output:** frozen candidate models and complete training records.

## Unit 47 — Robustness and uncertainty

Test performance across:

- multiple noise levels;
- forward-model mismatch;
- in-distribution and meaningful distribution-shift cases;
- parameter regimes that are intrinsically difficult;
- repeated seeds or resampled test instances.

Where uncertainty is estimated, assess calibration or coverage rather than plotting error bars without validation.

**Output:** robustness matrix and failure-case gallery.

## Unit 48 — Ablations and scientific interpretation

- remove or alter the learned components that supposedly matter;
- compare matched classical, learned and hybrid variants;
- test sensitivity to training-set size and regularisation;
- distinguish numerical, statistical and modelling error;
- state what the experiment does not establish.

**Output:** final results table and the central scientific interpretation.

## Unit 49 — Reproducibility and technical report

- rerun the principal result from a clean environment or fresh checkout;
- remove accidental dependencies and hidden state;
- document hardware, seeds, versions and runtime;
- write the methods, evaluation and limitations before polishing the introduction;
- ensure every headline claim points to an experiment.

**Output:** reproducible release candidate and draft technical report.

## Unit 50 — Communication and external feedback

- give a 10–15 minute talk or recorded walkthrough;
- ask at least two people for targeted feedback, ideally one ML practitioner and one domain/applied-maths researcher;
- revise claims, figures, README and code based on the feedback;
- publish or share only after checking data rights, confidentiality and repository hygiene.

**Output:** finished project, report, concise presentation and a list of genuinely open research questions.

***

# Phase 11 — Synthesis and continuation

## Unit 51 — Technical synthesis and career evidence

Create a short evidence map linking capabilities to artifacts:

- Python/scientific computing → implementation bank;
- classical ML/statistics → evaluated pipelines and problem sets;
- optimisation → tested solvers and convergence experiments;
- PyTorch → mini-project and capstone models;
- JAX → differentiable scientific computation;
- scientific ML/inverse problems → capstone report;
- research communication → talk, feedback and paper notes.

Identify gaps using actual failed tasks or role/research requirements, not anxiety. Improve one weak artifact rather than starting something new.

### Output

A concise portfolio/research index and a technically honest statement of current strengths and limits.

## Final synthesis unit (nominally Unit 52) — Retrospective and next-stage decision

Review the learning log, commits, experiments, conversations and project evidence. Answer:

- What can I now derive, code, test and explain that I could not do at the start?
- Which topics produced durable skill, and which were merely consumed?
- Which project failures revealed the most useful gaps?
- Do I now want to specialise in scientific ML, inverse problems, optimisation for ML, probabilistic modelling, forecasting, generative modelling or another direction?
- Which community relationships should continue?
- What maintenance is required for the existing projects?

Choose **one** focused next module or research question. Archive stale roadmap items and write only the next 8–12 weeks in detail.

### Output

A programme retrospective, a maintenance checklist and a focused next-quarter roadmap.

***

# What I am deliberately NOT studying yet

These are legitimate subjects, but they should become separate modules only when a research direction or job requires them:

- causal inference;
- detailed time-series / forecasting theory;
- reinforcement learning;
- advanced Bayesian computation / MCMC;
- advanced hierarchical / multilevel modelling beyond the introductory partial-pooling treatment in Week 14;
- probabilistic graphical models in depth;
- advanced generative modelling;
- advanced LLM engineering;
- RAG / agent systems;
- MLOps;
- cloud infrastructure;
- distributed training;
- Kubernetes;
- advanced C++;
- specialised optimal transport;
- specialised scientific ML beyond the capstone;
- advanced learned inverse-problem architectures / operator learning beyond the single orientation and capstone method.

Two particularly plausible next modules after this programme are:

1. **time series / forecasting**, for employability in forecasting-heavy roles;
2. **generative modelling / optimal transport / advanced inverse problems**, for research specialisation.

***

# Completion criteria

The programme is complete when I can do the following.

## Coding

- manipulate numerical arrays and datasets confidently;
- use NumPy and pandas fluently;
- write reasonably clean Python functions and modules;
- vectorise numerical computations;
- debug numerical code;
- write basic tests;
- use Git;
- use Python environments;
- structure a small project;
- use scikit-learn, SciPy, CVXPY and PyTorch without treating them as magic;
- use JAX transformations for a small differentiable scientific-computing problem;
- validate gradients numerically;
- package, test and reproduce a small scientific codebase rather than relying only on notebooks.

## Data science

- clean and explore a dataset;
- query and aggregate data with basic SQL;
- build preprocessing pipelines;
- handle numerical and categorical variables;
- construct sensible baselines;
- prevent data leakage;
- use cross-validation;
- tune models without contaminating the test set;
- evaluate regression and classification;
- assess probability calibration;
- quantify uncertainty in empirical comparisons;
- interpret models cautiously;
- communicate assumptions and limitations.

## Statistical learning

Understand:

- empirical versus population risk;
- regression;
- classification;
- generative versus discriminative models;
- GLM idea;
- bias and variance;
- regularisation;
- model selection;
- cross-validation;
- calibration;
- SVMs and kernels;
- trees and ensembles;
- PCA and clustering;
- basic learning theory.

## Statistics

Be comfortable with:

- sampling variability;
- bootstrap;
- confidence intervals;
- permutation tests;
- effect sizes;
- multiple-comparison issues conceptually;
- uncertainty in model comparisons;
- prior, likelihood and posterior;
- credible intervals versus confidence intervals;
- prior predictive and posterior predictive distributions;
- posterior predictive checking;
- weakly informative priors conceptually;
- partial pooling and shrinkage.


## Statistical modelling craft

Be able to ask and answer:

- What is random and what is conditioned on?
- What is the data-generating story?
- Why is this likelihood appropriate?
- Why this link function?
- Are the observations plausibly independent?
- Is there heteroskedasticity, overdispersion or hierarchical structure?
- Are interactions or transformations needed?
- What do the residuals indicate?
- Does the fitted model reproduce important features of the data?
- Is the conclusion sensitive to reasonable modelling choices?
- Am I making a predictive, descriptive, explanatory or causal claim?
- Would partial pooling be more appropriate than fitting groups independently?

## Optimisation

Understand and be able to use:

- gradient descent;
- line search;
- Newton;
- BFGS / L-BFGS;
- convexity;
- constrained convex optimisation;
- duality;
- KKT conditions;
- projected gradient;
- proximal gradient;
- stochastic gradient;
- SGD;
- momentum;
- Adam;
- SciPy optimisation;
- CVXPY.

## Probabilistic ML

Understand:

- likelihood-based modelling;
- Bayesian decision ideas;
- prior, likelihood and posterior;
- prior predictive and posterior predictive distributions;
- Bayesian model checking conceptually;
- hierarchical / partial-pooling ideas at an introductory level;
- latent variables;
- Gaussian mixture models;
- EM;
- Bayesian linear regression;
- Gaussian processes;
- predictive uncertainty.

## Inverse problems × ML

Be able to:

- formulate a simple linear inverse problem;
- explain instability / ill-conditioning;
- use Tikhonov and sparse regularisation;
- connect regularisation to Bayesian priors / MAP estimation;
- compare reconstruction quality under different noise and regularisation levels;
- explain where learned priors, plug-and-play methods and unrolled optimisation enter;
- distinguish model-based, hybrid and purely learned reconstruction approaches.

## Modern ML

Understand:

- neural networks;
- backpropagation;
- automatic differentiation;
- training loops;
- optimisation and regularisation;
- CNNs;
- representation learning;
- embeddings;
- the basic attention operation and why it is useful.

Optional, direction-dependent literacy:

- transformer blocks beyond the basic attention operation;
- major modern generative-model families;
- the transport / ODE viewpoint behind flow matching.

## Scientific-ML project and research practice

Be able to:

- define a forward model and a defensible data-generating process;
- construct strong classical, learned and hybrid baselines;
- design leakage-safe splits, robustness tests and ablations;
- separate numerical, statistical and modelling error;
- make uncertainty claims only when they have been evaluated;
- reproduce the main result from a clean environment;
- communicate the method, evidence, limitations and failures in code, writing and a short talk;
- seek and use technical feedback from the relevant community.

***

# Minimal note system

Do not build an elaborate knowledge-management system.

Use:

```text
Projects/
└── Machine Learning/
    ├── README.md
    ├── ML Roadmap.md
    ├── ML Learning Log.md
    ├── Concepts/
    ├── Papers/
    ├── Exercises/
    └── Projects/
```

`README.md` states the long-term purpose, working principles and index of the best artifacts. It changes rarely. `ML Roadmap.md` controls active priorities. `ML Learning Log.md` preserves chronological continuity. Code remains in Git repositories; the `Exercises/` and `Projects/` entries may be links/indexes rather than duplicated code.

***

## `ML Roadmap.md`

This document.

At the top keep only:

```markdown
## Current

Week 4 — Quasi-Newton methods

## Next

Week 5 — Convexity, constraints, duality and KKT
```

Check off weeks as they are completed.

Do not maintain a second planning system.

***

## `ML Learning Log.md`

Use one continuous note.

After each substantial study session write:

```markdown
## 2026-09-16

### Learned
What I now understand.

### Coded
What I actually implemented.

### Unclear
One or two things I still do not understand.

### Next
The next concrete action.
```

Aim for roughly **5–10 lines**.

The purpose is continuity, not documentation of every minute spent studying.

Do not write lecture notes.

## Long-term maintenance cadence

The system should survive beyond the final synthesis unit without becoming a second job.

### After each substantive session

- append the short Learned / Coded / Unclear / Next checkpoint;
- commit working code or record why the experiment failed;
- leave one explicit next action so restarting is easy.

### Weekly — 10 minutes

- update `Current` and `Next` in the roadmap;
- link the week's main code/output from the log;
- remove or defer tasks that are no longer relevant;
- check that the next week contains a concrete coding deliverable.

### Monthly — 30–60 minutes

- rerun or test one important older artifact;
- update dependencies only when useful and record breaking changes;
- promote genuinely reusable knowledge to a concept note;
- update the project index with status: `active`, `maintained`, `finished` or `archived`;
- review whether community interaction and light reading are supporting the work rather than displacing it.

### Quarterly — 60–90 minutes

- review evidence produced, not hours planned;
- archive stale roadmap items;
- choose at most one main technical theme and one project for the next quarter;
- check backup/remote status and whether key environments can still be recreated;
- write a short retrospective and the next 8–12 weeks only.

Do not rewrite the whole annual plan whenever interests change. Preserve it as a record, adjust the active roadmap, and document the reason for major changes.

***

## `Concepts/`

Create a concept note only when something is:

1. important;
2. difficult;
3. likely to be useful again.

Examples:

```text
Bias-variance.md
Cross-validation.md
Logistic regression.md
BFGS.md
KKT conditions.md
Proximal gradient.md
SVM and kernels.md
Bootstrap.md
Bayesian updating.md
Posterior predictive checks.md
Partial pooling.md
Statistical inference.md
Generalisation.md
PCA.md
EM algorithm.md
Backpropagation.md
Attention.md
Gaussian processes.md
Inverse problems and learned regularisation.md
Flow matching.md
```

A concept note should normally contain:

```markdown
# Concept

## Problem

What problem does this solve?

## Core idea

Explain it in my own words.

## Mathematics

Only the essential equations.

## Implementation

What does this look like computationally?

## Failure modes

When does it go wrong?
```

Do not create a concept note for every section of a book.

***

# Code versus notes

Keep code in Git.

Keep understanding in Obsidian.

Do not duplicate everything in both places.

A useful rule:

> If the information is primarily "what did the computer do?", it belongs in the notebook, code, test or README.

> If the information is primarily "what do I now understand?", it belongs in Obsidian.

***

# Learning rule

For each important method:

1. read enough to understand the idea;
2. close the book;
3. derive the important equations;
4. solve a few problems;
5. implement or use it;
6. experiment with it;
7. write down what happened.

The measure of progress is not:

> "I read Chapter 6."

It is:

> "I can derive the objective, implement or use the method, test it properly, explain when it works, and recognise when it fails."

***

# How to read an ML paper

This is a **reference template**, not a scheduled study week.

Do not begin by reading every line from page 1 to the appendix.

First identify the following.

## 1. Problem

What is the paper actually trying to solve?

Can I express the problem mathematically?

## 2. Object being learned

What is the model?

For example,

$$
f_\theta(x),
\qquad
p_\theta(y\mid x),
\qquad
p_\theta(x),
\qquad
v_\theta(x,t).
$$

## 3. Objective

What quantity is being minimised or maximised?

Write down the central objective:

$$
\min_\theta L(\theta).
$$

Understand every important term.

## 4. Optimisation

How is the objective actually optimised?

Identify:

- optimiser;
- learning rate;
- batch size;
- regularisation;
- stopping rule;
- important hyperparameters.

## 5. Data

What information does the model see?

Understand:

- training data;
- validation data;
- test data;
- preprocessing;
- augmentation;
- possible leakage.

## 6. Evaluation

What metric determines whether the method worked?

Ask whether the metric really measures the claimed improvement.

## 7. Baselines

What simpler or established methods is the paper compared against?

A result is difficult to interpret without a meaningful baseline.

## 8. Main experiment

Find the one table or figure containing the central empirical claim.

Understand that before reading every secondary experiment.

## 9. Contribution

Write one sentence:

> Before this paper we had X; the paper proposes Y; evidence Z suggests that Y improves or explains X in some specified way.

If I cannot write this sentence, I probably have not understood the paper.

## 10. Questions

Record:

- what I do not understand;
- assumptions that appear important;
- surprising experimental behaviour;
- possible alternative explanations;
- one modification I would try.

A paper note can use:

```markdown
# Paper title

## Problem
## Main idea
## Mathematical formulation
## Objective
## Optimisation
## Data
## Experiments and baselines
## Main result
## What I don't understand
## Questions / possible extensions
```

***

# After the extended programme

Do **not** automatically start another broad curriculum.

Choose the next module based on the direction that has become useful.

Possible focused extensions:

- forecasting / time series;
- causal inference;
- reinforcement learning;
- advanced Bayesian modelling;
- generative modelling;
- optimal transport and ML;
- advanced inverse problems + learned models / operator learning;
- scientific ML;
- ML systems / deployment.

At that point the learning should become problem-driven rather than syllabus-driven. If any core or project unit needed extra calendar time, that is expected; completion is determined by the evidence and outputs, not elapsed weeks.
