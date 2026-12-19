# Glossary

One-line definitions of every NLP/ML term used in the project, alphabetical.
New terms are added at each step (the step number is in brackets).

| Term | Definition |
|------|------------|
| **Config file** [0] | A file (here YAML) that holds settings such as paths, seed and hyperparameters, so code does not hard-code them. |
| **Data leakage** [0] | When information that would not be available in real use (or that reveals the answer) sneaks into training, so scores look better than they really are. Studied in step 2. |
| **Random seed** [0] | A starting number for a random number generator. The same seed gives the same "random" sequence, which makes results reproducible. |
| **Reproducibility** [0] | Being able to rerun the project and get exactly the same numbers. |
| **Smoke test** [0] | A minimal test that checks the basics work (the package imports, libraries are installed) before testing real logic. |
| **Test set** [0] | Data held back until the very end and used once to estimate real-world performance. Never used for choosing models. |
| **Validation set** [0] | Data used to compare models and choose settings. It is separate from training data and from the test set. |
| **Virtual environment** [0] | An isolated Python installation per project, so its package versions don't clash with other projects. |
