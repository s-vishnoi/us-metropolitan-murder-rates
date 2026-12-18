# Poverty and ethnic diversity predict US metropolitan murder rates over 60 years

Why did murder counts fall sharply in New York and Los Angeles after the early 1990s while Chicago followed a different path? We studied **344 U.S. metropolitan areas from 1960 to 2020** to test how well population, poverty and demographic composition account for differences across places and over time.

**The best-performing model let relationships change gradually from year to year.** A single set of coefficients shared across all metros and years ranked last among the 12 specifications in [Figure 3A](figures/fig3A.pdf).

[![Observed and fitted annual murder counts in Chicago, New York–Newark, Los Angeles–Long Beach and Atlanta from 1960 to 2020](figures/fig4.png)](figures/fig4.pdf)

*Figure 4. Points show observed annual murder counts on a base-10 log scale. Lines show model fits and shaded bands show uncertainty. The fitted curves capture the steep declines in New York and Los Angeles but smooth over some of Chicago’s sharp year-to-year changes.*

## What the model comparisons show

- **Time matters.** Allowing the baseline to vary by year improved the score more than allowing it to vary by metro alone. The strongest model used random-walk priors, which let estimates evolve while borrowing information from adjacent years. [Compare model specifications](figures/fig3A.pdf)
- **Predictors contributed unequally.** Removing the number of people living in poverty reduced the score more than removing unemployment or education. The largest drop came from omitting the Black or African American population count. [Compare predictor omissions](figures/fig3B.pdf)

These comparisons measure predictive information in aggregate metro data. They cannot establish causal effects or support conclusions about individual behavior. Correlated predictors can also share information, so each omission measures what that variable adds given the others.

## How to inspect the analysis

1. **Build the panel.** [Notebooks 01–06](notebooks/README.md) match crime records across agencies, address reporting gaps and merge demographic and socioeconomic data.
2. **Check the population baseline.** [Notebook 07](notebooks/07_figures_1_2_local.ipynb) examines how murder counts scale with metro population and how that relationship changes over time.
3. **Compare Bayesian models.** [Notebook 08](notebooks/08_figures_3_4_bayesian.ipynb) checks chain convergence, compares pooled and hierarchical models, and plots fitted trajectories. The [Stan modeling code](src/pystan_cobb_douglas_mod.py) computes WAIC on the expected log predictive density scale, where higher scores are better. This comparison estimates predictive fit within the study design. It does not test forecasts on future years.

## Setup

```bash
conda env create -f environment.yml
conda activate nature-cities-murders
jupyter lab
```

See [`notebooks/README.md`](notebooks/README.md) for the notebook order. Data sources and expected file locations are documented in [`data/README.md`](data/README.md). The processed data and fitted models required to reproduce the Bayesian figures are available to editors and reviewers upon request.

Code is released under the [MIT License](LICENSE).

