# Copyright 2024 Xanadu Quantum Technologies Inc.
# Modified by Albert Nieto, 2024.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility functions for hyperparameter search

Source: adapted from XanaduAI/qml-benchmarks, commit 95e5a07e8e9e75ba7e24e67fb32b030112a1309a,
``src/qml_benchmarks/hyperparam_search_utils.py``.
Differs: ``read_data`` always takes the last column as labels, and values are read with
``ast.literal_eval`` in place of ``eval``.
"""

import ast
import contextlib
import csv

import numpy as np
import pandas as pd


def read_data(path):
    """Read data from a csv file where each row is a data sample.
    The columns are the input features and the last column specifies a label.

    Return a 2-d array of inputs and an array of labels, X,y.

    Args:
        path (str): path to data
    """
    # The data is stored on a CSV file with the last column being the label
    data = pd.read_csv(path, header=None)
    X = data.iloc[:, :-1].values
    y = data.iloc[:, -1].values
    return X, y


def construct_hyperparameter_grid(hyperparameter_settings, classifier_name):
    """Constructs a grid of hyperparameters from the dictionary of hyperparameter
    settings for a given classifier.

    Args:
        hyperparameter_settings (dict): a dictionary of hyperparameter settings
        classifier_name (str): classifier name

    Returns:
        hyperparameter_grid (dict): A grid of hyperparameters to search
    """
    hyperparams = hyperparameter_settings[classifier_name].keys()
    hyperparameter_grid = {}

    for hyperparam in hyperparams:
        if hyperparameter_settings[classifier_name][hyperparam]["type"] == "list":
            val = hyperparameter_settings[classifier_name][hyperparam]["val"]
            dtype = hyperparameter_settings[classifier_name][hyperparam]["dtype"]
            if dtype == "tuple":
                hyperparameter_grid[hyperparam] = [ast.literal_eval(v) for v in val]
            else:
                hyperparameter_grid[hyperparam] = np.array(val, dtype=dtype)

    return hyperparameter_grid


def csv_to_dict(file_path):
    """Read a csv file of ``hyperparameter,value`` rows into a dictionary.

    Values are converted with :func:`ast.literal_eval`, so ``3`` becomes an
    int, ``1e-05`` a float, ``True`` a bool and ``(8, 8)`` a tuple. Anything
    that is not a Python literal (for example ``rbf``) stays a string.

    Args:
        file_path (str): path to csv file
    """
    result = {}
    with open(file_path) as csvfile:
        csvreader = csv.reader(csvfile)
        next(csvreader)  # skip the header
        for row in csvreader:
            hyperparameter, value = row
            with contextlib.suppress(ValueError, SyntaxError):
                value = ast.literal_eval(value)  # not a literal: keep the string
            result[hyperparameter] = value
    return result
