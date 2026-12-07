"""Run the CoreFinder pipeline from the checkout."""

import sys

from corefinder.pipeline import main


if __name__ == "__main__":
    main(["run", *sys.argv[1:]])
