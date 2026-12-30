from copy import copy
from numpy import ndarray
from grandlantern.backend import np
from grandlantern.matrix import Matrix
from grandlantern.layers import Layer
from grandlantern.metrics import Metric, Loss
from grandlantern.optimizers import Optimizer
from grandlantern.dataiterators import DatasetIterator
from grandlantern.generators import BaseGenerator
from grandlantern.dataiterators import TOKEN_BOS, TOKEN_EOS


class Model():
    model: Layer
    n_epochs: int
    dataset_it: DatasetIterator
    loss_fn: Loss
    metric_fn: Metric
    optimizer: Optimizer
    generator: BaseGenerator
    fit_error: ndarray
    val_error: ndarray

    def __init__(self, model: Layer, n_epochs: int, dataset_iterator: DatasetIterator, loss_function: Loss, metric_function: Metric, optimizer: Optimizer, generator: BaseGenerator = None):
        self.model = model
        self.n_epochs = n_epochs
        self.dataset_it = dataset_iterator
        self.loss_fn = loss_function
        self.metric_fn = metric_function
        self.optimizer = optimizer
        self.generator = generator
        self.fit_error = None
        self.val_error = None
        return
    
    def model_forward(self, X, **kwargs):
        y = self.model.forward(X, **kwargs)
        return y
    
    def collect_params_reguls(self):
        parameters = self.model.get_parameters()
        reg_loss = self.model.regularize()
        return parameters, reg_loss

    def zero_grad(self):
        for parameter in self.model.get_parameters():
            parameter.grad_ = None
        return

    def train(self, dataset_iterator: DatasetIterator):
        sum_loss_train = 0
        sum_metric_train = 0

        for (X_batch, y_batch) in dataset_iterator():
            self.zero_grad()
            y_pred = self.model_forward(**X_batch, train_mode = True, reset_cache = True)
            loss = self.loss_fn(y_batch, y_pred)

            parameters, reg_loss = self.collect_params_reguls()
            loss = loss + reg_loss
            loss.backward()
            self.optimizer.optimize(parameters)
            # print(Matrix.mean(loss))

            metric = self.metric_fn(y_batch, y_pred)

            sum_loss_train += float(loss.value)
            sum_metric_train += float(metric)

        loss_train = sum_loss_train / dataset_iterator.n_batches
        metric_train = sum_metric_train / dataset_iterator.n_batches

        return loss_train, metric_train

    def test(self, dataset_iterator: DatasetIterator):
        sum_loss_val = 0
        sum_metric_val = 0

        for (X_batch, y_batch) in dataset_iterator():
            y_pred = self.model_forward(**X_batch, train_mode = False, reset_cache = True)

            loss = self.loss_fn(y_batch, y_pred)
            metric = self.metric_fn(y_batch, y_pred)

            sum_loss_val += float(loss.value)
            sum_metric_val += float(metric)

        loss_val = sum_loss_val / dataset_iterator.n_batches
        metric_val = sum_metric_val / dataset_iterator.n_batches

        return loss_val, metric_val

    def fit(self, X: ndarray, y: ndarray, X_val: ndarray = None, y_val: ndarray = None):

        train_dataset_iterator = copy(self.dataset_it)
        train_dataset_iterator.fill(X, y)
        self.fit_error = np.zeros((self.n_epochs))

        val_dataset_iterator = None
        if (X_val is not None) and (y_val is not None):
            val_dataset_iterator = copy(self.dataset_it)
            val_dataset_iterator.shuffle = False
            val_dataset_iterator.fill(X_val, y_val)
            self.val_error = np.zeros((self.n_epochs))

        for epoch in range(self.n_epochs):
            loss_train, metric_train = self.train(train_dataset_iterator)

            loss_msg = f"Epoch {epoch + 1:>4d}: Train loss {self.loss_fn}: {loss_train:>7f} "
            metric_msg = f"Epoch {epoch + 1:>4d}: Train metric {self.metric_fn}: {metric_train:>7f} "
            self.fit_error[epoch] = loss_train

            if (X_val is not None) and (y_val is not None):
                loss_val, metric_val = self.test(val_dataset_iterator)

                loss_msg += f" Test loss {self.loss_fn}: {loss_val:>7f} "
                metric_msg += f" Test metric {self.metric_fn}: {metric_val:>7f} "
                self.val_error[epoch] = loss_val

            print(loss_msg)
            print(metric_msg)
            print(len(metric_msg) * "-")
        return self

    def predict(self, X: ndarray):
        X = Matrix(X)
        predict_dataset_iterator = copy(self.dataset_it)
        predict_dataset_iterator.shuffle = False
        predict_dataset_iterator.fill(X)

        y_pred = None
        for (X_batch, _) in predict_dataset_iterator():
            if self.generator is not None:
                y_batch_pred = self.generator.generate(self.model, **X_batch)
            else:
                y_batch_pred = self.model_forward(**X_batch, train_mode = False, reset_cache = True)

            if y_pred is None:
                y_pred = y_batch_pred
            else:
                y_pred = Matrix.concat([y_pred, y_batch_pred], axis=0)
        return y_pred.value

    def make_constant_model(self):
        self.model.make_constant()
        return self

    def __str__(self):
        model_str = str(self.model)
        return model_str