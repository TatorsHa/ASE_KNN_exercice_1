# KNN on MNIST

Compare four k-nearest-neighbor classifiers on the included MNIST digit data:

- **Euclidean basic:** sorts neighbors by Euclidean distance.
- **Euclidean optimised:** uses squared Euclidean distance, avoiding the square root.
- **Manhattan basic:** sorts neighbors by Manhattan distance.
- **Manhattan optimised:** reuses an array and partially sorts distances, falling back
  to a full sort for ties at the neighbor boundary.

## Requirements and running

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12 or newer. From the
project directory, run:

```powershell
uv run python main.py
```

## Configuration and results

The script tests k values **1, 3, 5, 10, and 15**

For each model and k, the program prints accuracy and the time spent fitting
and predicting. It saves the confusion matrices to
`plots/confusion_matrices.png`.

###  Results

**k=1:**
Euclidean basic (k=1): Accuracy: 88.60%, Runtime: 1.477 s
Euclidean optimised (k=1): Accuracy: 88.60%, Runtime: 1.405 s
Manhattan (k=1): Accuracy: 87.50%, Runtime: 1.404 s
Manhattan optimised (k=1): Accuracy: 87.50%, Runtime: 0.903 s

**k=3:**
Euclidean basic (k=3): Accuracy: 87.80%, Runtime: 1.423 s
Euclidean optimised (k=3): Accuracy: 87.80%, Runtime: 1.403 s
Manhattan (k=3): Accuracy: 85.10%, Runtime: 1.526 s
Manhattan optimised (k=3): Accuracy: 85.10%, Runtime: 1.000 s

**k=5:**
Euclidean basic (k=5): Accuracy: 87.50%, Runtime: 1.510 s
Euclidean optimised (k=5): Accuracy: 87.50%, Runtime: 1.496 s
Manhattan (k=5): Accuracy: 85.50%, Runtime: 1.500 s
Manhattan optimised (k=5): Accuracy: 85.50%, Runtime: 0.981 s

**k=10:**
Euclidean basic (k=10): Accuracy: 85.90%, Runtime: 1.497 s
Euclidean optimised (k=10): Accuracy: 85.90%, Runtime: 1.489 s
Manhattan (k=10): Accuracy: 82.90%, Runtime: 1.491 s
Manhattan optimised (k=10): Accuracy: 82.90%, Runtime: 0.961 s

**k=15:**
Euclidean basic (k=15): Accuracy: 83.50%, Runtime: 1.492 s
Euclidean optimised (k=15): Accuracy: 83.50%, Runtime: 1.488 s
Manhattan (k=15): Accuracy: 80.70%, Runtime: 1.489 s
Manhattan optimised (k=15): Accuracy: 80.70%, Runtime: 0.941 s

## Discussion

The euclidian distance metric preforms a bit better on all different k values. It is surprising to me that the takeing only the closest enighbour performs the best overall. As one would expect removing the sqrt from the euclidiean and improving the sorting improves the running time of the algorithms.

Looking at the confusion matrix I did expect 4 and 9 to be one of the most common errors, but I also expected 1 and 7 to be confsused more often, which did not happen. The second most common error is apparently that 2 gets confused with 1 which I do not fully udnerstand as a 2 is in my eyes pretty distinct from a 1. Maybe because people write 2 so often (almost as often as 1's) their writing gets more and more simplified over time, leading to this result.


## Data and project files

- [Data/MNIST](Data/MNIST): 1,000 training and 1,000 test rows. Each row has a
  digit label followed by 784 pixel values.
- [preprocessing.py](preprocessing.py): loads the CSV files and normalizes pixels
  to the range 0-1.
- [KNN](KNN): the four classifier implementations.
- [plotting.py](plotting.py): generates the confusion-matrix plot.
- [tests](tests): model, comparison, and plotting tests.

Run the tests with:

```powershell
uv run python -m unittest discover -s tests -v
```

## AI disclaimer

I used AI to setup the project and to generate the plots and the main file. The KNN implementation are ones I previously used in other classes. The readme file is 90% hand written.