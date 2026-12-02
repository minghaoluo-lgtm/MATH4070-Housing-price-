"""Run the housing experiments and verify the generated results."""
from model.run_experiments import main
from model.verify_results import verify


if __name__ == '__main__':
    output = main()
    verify(output)
