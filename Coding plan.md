# Learning to Code — Study Plan

**Goal:** Become proficient in Python, SQL, and professional scientific software development, with emphasis on scientific computing, optimisation, and machine learning.

**Time budget:** 4–5 hours/week  
**Structure:** Work by module, not by week.

---

## Module 1 — Python

**Core resource:** University of Helsinki Python Programming MOOC  
https://programming-26.mooc.fi/

Focus on:

- [ ] Functions, control flow, and data structures
- [ ] File handling and exceptions
- [ ] Modules and packages
- [ ] Classes and object-oriented programming
- [ ] Independent programming exercises

**Milestone:** Write a small Python program from scratch without AI assistance.

---

## Module 2 — Scientific Python

**Core resource:** Scientific Python Lectures  
https://lectures.scientific-python.org/

Focus on:

- [ ] NumPy arrays, vectorisation, and broadcasting
- [ ] Linear algebra and sparse matrices
- [ ] SciPy optimisation and numerical methods
- [ ] Matplotlib
- [ ] pandas
- [ ] Moving useful code out of notebooks into reusable modules

**Milestone:** Implement a numerical algorithm such as gradient descent, ISTA, or FISTA and produce convergence plots.

---

## Module 3 — SQL

**Core resource:** SQLBolt  
https://sqlbolt.com/

Learn:

- [ ] `SELECT`, `WHERE`, `ORDER BY`
- [ ] `JOIN`
- [ ] `GROUP BY`, aggregation, `HAVING`
- [ ] Subqueries
- [ ] CTEs
- [ ] Window functions

Then use **DuckDB** from Python on real CSV/Parquet data:  
https://duckdb.org/docs/stable/clients/python/overview

**Milestone:** Query and analyse a real dataset using SQL, then pass the result into Python for modelling or visualisation.

---

## Module 4 — Software Development

**Core resource:** Scientific Python Development Guide  
https://learn.scientific-python.org/development/

Learn these while developing actual code:

- [ ] Git and GitHub
- [ ] Terminal/Bash basics
- [ ] Virtual environments and dependencies
- [ ] `pytest`
- [ ] Debugging
- [ ] Profiling
- [ ] Packaging
- [ ] Documentation
- [ ] Basic continuous integration

**Milestone:** Produce a tested, documented Python package that can be installed and run by someone else.

---

## Module 5 — Integrated Project

Build **one substantial project**, rather than many small portfolio projects.

A good choice is a scientific/optimisation or forecasting project that uses the full stack:

- [ ] Obtain or generate data
- [ ] Store/query data with SQL where appropriate
- [ ] Perform numerical work in NumPy/SciPy
- [ ] Implement the main model or algorithm yourself
- [ ] Compare against established libraries
- [ ] Add tests
- [ ] Add reproducible experiments
- [ ] Document installation and usage
- [ ] Publish the repository on GitHub
- [ ] Write a concise project page for your website

**Milestone:** Another technically competent person can clone the repository, reproduce the experiments, and understand the design.

---

# Working Method

For each study session:

1. **Learn:** read/watch only what is needed for the current topic.
2. **Code:** type and modify the examples yourself.
3. **Build:** apply the idea to your own small problem.
4. **Debug:** diagnose errors yourself before asking AI.
5. **Review:** use AI for code review, explanations, tests, and alternative approaches.

The main measure of progress is not course completion. It is whether you can independently write, debug, test, and structure unfamiliar code.

---

# Do Not Learn Yet

Unless a project or job specifically requires them, postpone:

- C++
- Julia
- JavaScript/TypeScript
- Docker beyond basic exposure
- AWS/Azure/GCP certifications
- Kubernetes
- additional Python courses

Python + SQL + Git + testing + scientific computing is the core.
