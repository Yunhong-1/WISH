"""Pre+Real post: use pretreatment and observed follow-up CT with baseline clinical variables.

Fit one model per received regimen or predict factual prognostic risk.
"""

if __package__:
    from .train_generated_post_survival import run_survival
else:  # Direct invocation from the command line.
    from train_generated_post_survival import run_survival


def main(argv=None):
    run_survival("pre-real", __doc__, argv)


if __name__ == "__main__":
    main()
