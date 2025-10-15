from tqdm import tqdm
from pathlib import Path
import numpy as np
import torch

from sklearn.model_selection import LeaveOneGroupOut
from .model_base import Model

from exps.utils.parallel import device
from exps import logger


class RegModel(Model):
    """
    Python translation of Pereira et al. (2018)'s ridge regression model.
    Learns a separate regression model for each target dimension and automatically
    chooses a regularization parameter for each target dimension.
    """

    def __init__(self, k_folds: int = 5):
        self.k_folds = k_folds
        # weight matrix, shape (num_target_dimensions, num_brain_dimensions + 1),
        # includes intercept
        self.weights = None

        # 1D array of the regularization parameter used for each target dimension
        self.regularization_params = None

    @property
    def model_type(self):
        return "ridge_reg"

    @property
    def params(self):
        return {
            "weights": self.weights.detach().cpu().to(torch.float64).numpy(),
            "regularization_params": self.regularization_params.detach().cpu().to(torch.float64).numpy(),
        }

    def load(self, params_file: Path | str):
        params = np.load(params_file)
        self.weights = torch.from_numpy(params["weights"]).to(torch.float32).to(device())
        self.regularization_params = (
            torch.from_numpy(params["regularization_params"]).to(torch.float32).to(device())
        )

    # based on the `learnDecoder` MATLAB script published by Pereira et al.
    def train(self, train_examples, train_targets, groups=None, params=None):
        train_examples = torch.from_numpy(train_examples).to(torch.float32).to(device())
        train_targets = torch.from_numpy(train_targets).to(torch.float32).to(device())

        # append a vector of ones so we can learn weights and biases together
        extra_ones = torch.ones((train_examples.shape[0], 1)).to(device())
        train_examples = torch.hstack([train_examples, extra_ones])

        # define range of possible regularization params
        if params is None:
            params = [0.1, 1, 10, 100, 1000, 10000, 100000]
        # do singular value decomposition (SVD) on the training set
        svd_examples = self._decompose_training_data(train_examples)

        # find the parameter that works best for each dimension
        min_err_idx = self._choose_reg_params(
            train_examples,
            train_targets,
            svd_examples,
            params,
            groups=groups,
        )

        self.weights, self.regularization_params = self._calculate_weights(
            train_examples, train_targets, svd_examples, min_err_idx, params
        )

    @staticmethod
    def _calculate_weights(train_examples, train_targets, svd_examples, min_err_idx, params):
        """
        Train a separate regression for each dimension of the target space

        Parameters:
            train_examples: array of shape (num_examples, num_voxels)
            train_targets: array of shape (num_examples, num_dimensions)
            svd_examples: decomposed version of `train_examples`
            min_err_idx: indices of the best best regularization parameters
            params: range of possible regularization parameters
        """

        num_target_dimensions = train_targets.shape[1]
        num_example_dimensions = train_examples.shape[1]

        # 1D array of regularization params that were used for each dimension
        r = torch.zeros(num_target_dimensions).to(device())

        # initialize weight matrix
        weight_matrix = torch.zeros(
            (num_example_dimensions, num_target_dimensions), dtype=torch.float32
        ).to(device())

        # find the weights for each target
        for cur_target in range(num_target_dimensions):
            regularization_param = params[min_err_idx[cur_target]]
            r[cur_target] = regularization_param

            # got good param, now obtain weights
            d_lambda = svd_examples["d"] + regularization_param * torch.eye(len(svd_examples["d"])).to(
                svd_examples["d"].device
            )
            d_lambda_inv = torch.diag(1 / torch.diag(d_lambda))
            k_lambda_inv = torch.matmul(torch.matmul(svd_examples["v"], d_lambda_inv), svd_examples["u"].T)

            # solve for weight matrix so we can compute residual
            weight_matrix[:, cur_target] = torch.matmul(
                torch.matmul(train_examples.T, k_lambda_inv), train_targets[:, cur_target]
            )

        return weight_matrix, r

    def _choose_reg_params(self, train_examples, train_targets, svd_examples, params, groups=None):
        """
        Find the best regularization parameter for each dimension

        Parameters:
            train_examples: array of shape (num_examples, num_voxels)
            train_targets: array of shape (num_examples, num_dimensions)
            svd_examples: decomposed version of `train_examples`
            # k_fold: number of inner cv
            params: range of possible training parameters

        Returns: array of shape (num_target_dimensions)
        """
        num_target_dimensions = train_targets.shape[1]
        if groups is not None:
            cv_err = np.zeros((len(params), num_target_dimensions))
            logo = LeaveOneGroupOut()
            for i in range(len(params)):
                regularization_param = params[i]
                err_recs = []
                for train_index, test_index in logo.split(train_examples, train_targets, groups=groups):
                    x_train, x_test = train_examples[train_index], train_examples[test_index]
                    y_train, y_test = train_targets[train_index], train_targets[test_index]
                    x_svd_train = self._decompose_training_data(x_train)
                    d_lambda = x_svd_train["d"] + regularization_param * torch.eye(
                        len(x_svd_train["d"])
                    ).to(x_svd_train["d"].device)
                    d_lambda_inv = torch.diag(1 / torch.diag(d_lambda))
                    k_lambda_inv = torch.matmul(
                        torch.matmul(x_svd_train["v"], d_lambda_inv), x_svd_train["u"].T
                    )

                    kp = torch.matmul(x_train.T, k_lambda_inv)

                    # compute S matrix of Hastie Trick X*KP
                    s = torch.matmul(x_test, kp)
                    s_norm = torch.tile(
                        1 - torch.diag(s).reshape(len(x_test), 1), (1, num_target_dimensions)
                    )
                    # solve for weight matrix so we can compute residual
                    weight_matrix = torch.matmul(kp, y_train)

                    y_diff_mat = y_test - (torch.matmul(x_test, weight_matrix))
                    y_diff_mat = y_diff_mat / s_norm
                    err = (1 / len(x_test)) * sum(y_diff_mat * y_diff_mat)
                    err_recs.append(err.cpu().to(torch.float64).numpy())

                cv_err[i] = np.mean(err_recs, axis=0)
            min_err_idx = np.argmin(cv_err, axis=0)

        else:
            assert self.k_folds <= 1, f"k_folds = {self.k_folds}, Need to provide groups"
            logger.info("k_folds <= 1. No cross-validation during training.")
            # cross-validation error
            cv_err = np.zeros((len(params), num_target_dimensions))
            for i in range(len(params)):
                regularization_param = params[i]
                # now we can obtain Kinv for any lambda doing
                # Kinv = V * (D + lambda*I)^-1 U'
                d_lambda = svd_examples["d"] + regularization_param * torch.eye(len(svd_examples["d"])).to(
                    svd_examples["d"].device
                )
                d_lambda_inv = torch.diag(1 / torch.diag(d_lambda))
                k_lambda_inv = torch.matmul(
                    torch.matmul(svd_examples["v"], d_lambda_inv), svd_examples["u"].T
                )

                # compute pseudoinverse of linear kernel
                kp = torch.matmul(train_examples.T, k_lambda_inv)

                # compute S matrix of Hastie Trick X*KP
                s = torch.matmul(train_examples, kp)
                s_norm = torch.tile(
                    1 - torch.diag(s).reshape(len(train_examples), 1), (1, num_target_dimensions)
                )
                # solve for weight matrix so we can compute residual
                weight_matrix = torch.matmul(kp, train_targets)

                y_diff_mat = train_targets - (torch.matmul(train_examples, weight_matrix))
                y_diff_mat = y_diff_mat / s_norm
                err = (1 / len(train_examples)) * sum(y_diff_mat * y_diff_mat)
                cv_err[i] = err.cpu().to(torch.float64).numpy()

            min_err_idx = np.argmin(cv_err, axis=0)

        return min_err_idx

    @staticmethod
    def _decompose_training_data(train_examples):
        """
        Helper method, performs SVD on the training data

        Parameters:
            train_examples: array of shape (num_examples, num_voxels)

        Returns: dictionary, with entries "u", "d", "v"
        """

        k0 = torch.matmul(train_examples, train_examples.T)
        u, d, v = torch.linalg.svd(k0, full_matrices=True)

        # reformat the output so that it has the same form as in MATLAB
        d = torch.diag(d)
        v = v.T

        return {"u": u, "v": v, "d": d}

    def test(self, test_examples):
        test_examples = torch.from_numpy(test_examples).to(torch.float32).to(device())
        weights = self.weights[:-1]
        intercept = self.weights[-1]

        return (torch.matmul(test_examples, weights) + intercept).detach().cpu().to(torch.float64).numpy()
