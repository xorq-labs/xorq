import functools
from typing import Callable

import cloudpickle
import numpy as np
import pyarrow as pa
import toolz
from attr import (
    field,
    frozen,
)
from attr.validators import (
    deep_iterable,
    instance_of,
    optional,
)

import xorq.expr.datatypes as dt
import xorq.expr.udf as udf
from xorq.common.utils.name_utils import make_name
from xorq.expr.ml.enums import ResponseMethod
from xorq.expr.ml.structer import KV_ENCODED_TYPE, KVEncoder, Structer
from xorq.expr.udf import make_pandas_expr_udf
from xorq.vendor import ibis


def _introspectable_curry(func):
    """Curry ``func`` and keep it a plain function to ``inspect`` and ``help``.

    A ``toolz.curry`` object shows ``'__no__default__'`` for every argument not
    yet given, and ``inspect.getsource`` refuses it. This wrapper is a real
    function whose ``__wrapped__`` is ``func``, so the signature, source and
    docstring are ``func``'s own. Calling it with some arguments still returns
    a ``toolz.curry`` that takes the rest.
    """

    @functools.wraps(func)
    def curried(*args, **kwargs):
        return toolz.curry(func)(*args, **kwargs)

    return curried


@toolz.curry
def fit_sklearn(df, target=None, *, cls, params):
    obj = cls(**dict(params))
    obj.fit(df, target)
    return obj


@toolz.curry
def fit_sklearn_args(df, *args, cls, params):
    instance = cls(**dict(params))
    instance.fit(df, *args)
    return instance


@toolz.curry
def fit_sklearn_series(df, col, cls, params):
    model = cls(**dict(params))
    model.fit(df[col])
    return model


@toolz.curry
def transform_sklearn(model, df):
    transformed = model.transform(df)
    return transformed


@toolz.curry
def transform_sklearn_series(model, df, col):
    return model.transform(df[col]).toarray().tolist()


@toolz.curry
def transform_sklearn_series_kv(model, df, col):
    return KVEncoder.encode(model, df[col])


@toolz.curry
def transform_sklearn_struct(convert_array, model, df):
    return convert_array(model.transform(df))


@toolz.curry
def predict_sklearn(model, df):
    predicted = model.predict(df)
    return predicted


@toolz.curry
def predict_proba_sklearn(model, df):
    """Predict class probabilities using sklearn model."""
    proba = model.predict_proba(df)
    return list(proba)


@toolz.curry
def decision_function_sklearn(model, df):
    """Compute decision function scores with consistent array output."""
    scores = np.asarray(model.decision_function(df))
    if scores.ndim == 1:
        return [[float(value)] for value in scores]
    return [row.tolist() for row in scores]


@toolz.curry
def feature_importances_sklearn(model, df):
    """Extract feature importances from sklearn model as a single row."""
    importances = model.feature_importances_
    return [importances.tolist()]


@toolz.curry
def kv_encode_output(model, df):
    """
    Convert sklearn transform output to Array[Struct{key, value}] encoded format.

    Enables fully deferred execution by using a fixed return type regardless
    of the actual output schema, which is resolved at execution time via
    get_feature_names_out().
    """
    return KVEncoder.encode(model, df)


@frozen
class DeferredFitOther:
    expr = field(validator=instance_of(ibis.Expr))
    target = field(validator=optional(instance_of(str)))
    features = field(
        validator=optional(deep_iterable(instance_of(str), instance_of(tuple))),
        converter=tuple,
    )
    fit = field(validator=instance_of(Callable))
    other = field(validator=instance_of(Callable))
    return_type = field(validator=instance_of(dt.DataType))
    name_infix = field(validator=instance_of(str))
    cache = field(default=None)

    def __attrs_post_init__(self):
        from xorq.caching import Cache  # noqa: PLC0415

        if not isinstance(self.cache, (Cache, type(None))):
            raise ValueError(
                f"cache must be of type Optional[Cache], is of type {type(self.cache)}"
            )
        if self.features is None or len(self.features) == 0:
            object.__setattr__(self, "features", tuple(self.expr.schema()))

    def make_name(self, prefix):
        to_tokenize = (self.fit, self.other)
        return make_name(prefix, to_tokenize)

    @property
    def schema(self):
        expr_schema = self.expr.schema()
        return ibis.schema({f: expr_schema[f] for f in self.features})

    @property
    def encoded_cols(self):
        return KVEncoder.get_kv_encoded_cols(self.expr, self.features)

    @property
    def fit_schema(self):
        base = self.schema
        if self.target:
            return base | ibis.schema({self.target: self.expr[self.target].type()})
        return base

    @property
    def model_udaf(self):
        return udf.agg.pandas_df(
            fn=toolz.compose(
                cloudpickle.dumps,
                self._inner_fit(
                    fit=self.fit,
                    target=self.target,
                    features=self.features,
                    encoded_cols=self.encoded_cols,
                ),
            ),
            schema=self.fit_schema,
            return_type=dt.binary,
            name=self.make_name(f"fit_{self.name_infix}"),
        )

    @property
    def deferred_model(self):
        deferred_model = self.model_udaf.on_expr(self.expr)
        if self.cache:
            deferred_model = deferred_model.as_table().cache(cache=self.cache)
        return deferred_model

    @functools.cache  # noqa: B019
    # if we don't cache this, we get extra tags
    def make_deferred_other(self, fn, return_type, name_infix):
        wrapped_fn = self._inner_other(
            other=fn,
            features=self.features,
            return_type=return_type,
            encoded_cols=self.encoded_cols,
        )
        deferred_other = make_pandas_expr_udf(
            computed_kwargs_expr=self.deferred_model,
            fn=wrapped_fn,
            schema=self.schema,
            return_type=return_type,
            name=self.make_name(name_infix),
        )
        return deferred_other

    @property
    def deferred_other(self):
        return self.make_deferred_other(
            fn=self.other,
            return_type=self.return_type,
            name_infix=self.name_infix,
        )

    @property
    def deferred_model_udaf_other(self):
        return (self.deferred_model, self.model_udaf, self.deferred_other)

    @staticmethod
    @toolz.curry
    def _inner_fit(df, fit, target, features, encoded_cols):
        df_decoded, features_decoded = KVEncoder.decode_encoded_columns(
            df, features, encoded_cols
        )
        args = (df_decoded[list(features_decoded)],) + (
            (df_decoded[target],) if target else ()
        )
        return fit(*args)

    @staticmethod
    @toolz.curry
    def _inner_other(model, df, other, features, return_type, encoded_cols):
        df_decoded, features_decoded = KVEncoder.decode_encoded_columns(
            df, features, encoded_cols
        )
        return pa.array(
            other(model, df_decoded[list(features_decoded)]),
            type=return_type.to_pyarrow(),
        )

    @classmethod
    def from_fitted_step(cls, fitted_step, mode=None):
        # Auto-detect mode if not specified (backward compat)
        if mode is None:
            if fitted_step.is_predict and not fitted_step.is_transform:
                mode = ResponseMethod.PREDICT
            else:
                mode = "transform"  # Default to transform

        kwargs = {
            "expr": fitted_step.expr,
            "target": fitted_step.target,
            "features": fitted_step.features,
            "cache": fitted_step.cache,
        }
        if mode == ResponseMethod.PREDICT:
            return cls(
                fit=fit_sklearn(
                    cls=fitted_step.step.typ, params=fitted_step.step.params_tuple
                ),
                other=predict_sklearn,
                return_type=fitted_step.predict_return_type,
                name_infix=ResponseMethod.PREDICT,
                **kwargs,
            )
        elif mode == "transform":
            structer = Structer.from_instance_expr(
                fitted_step.instance, fitted_step.expr, features=fitted_step.features
            )
            target = fitted_step.target if structer.needs_target else None
            match (
                structer.is_series,
                structer.is_kv_encoded,
                structer.struct_has_kv_fields,
            ):
                case (True, True, _):
                    (col,) = fitted_step.features
                    return cls(
                        fit=fit_sklearn_series(
                            col=col,
                            cls=fitted_step.step.typ,
                            params=fitted_step.step.params_tuple,
                        ),
                        other=transform_sklearn_series_kv(col=col),
                        return_type=KV_ENCODED_TYPE,
                        name_infix="transformed_encoded",
                        **kwargs
                        | {
                            "target": target,
                        },
                    )
                case (False, True, _):
                    # Pure KV-encoded output (struct is None)
                    return cls(
                        fit=fit_sklearn_args(
                            cls=fitted_step.step.typ,
                            params=fitted_step.step.params_tuple,
                        ),
                        other=kv_encode_output,
                        return_type=KV_ENCODED_TYPE,
                        name_infix="transformed_encoded",
                        **kwargs,
                    )
                case (False, False, True):
                    # Struct with KV-encoded fields
                    return cls(
                        fit=fit_sklearn_args(
                            cls=fitted_step.step.typ,
                            params=fitted_step.step.params_tuple,
                        ),
                        other=structer.get_convert_struct_with_kv(),
                        return_type=structer.return_type,
                        name_infix="transformed_struct_kv",
                        **kwargs,
                    )
                case _:
                    # Pure struct output (no KV columns)
                    return cls(
                        fit=fit_sklearn_args(
                            cls=fitted_step.step.typ,
                            params=fitted_step.step.params_tuple,
                        ),
                        other=transform_sklearn_struct(structer.get_convert_array()),
                        return_type=structer.return_type,
                        name_infix="transformed",
                        **kwargs,
                    )
        else:
            raise ValueError(f"Unknown mode: {mode}. Must be 'transform' or 'predict'")


@_introspectable_curry
def deferred_fit_other_sklearn(
    expr,
    target,
    features,
    cls,
    other,
    return_type,
    name_infix,
    params=(),
    cache=None,
):
    """Fit a scikit-learn estimator on ``expr`` and apply ``other`` to it, deferred.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    other : callable
        Called as ``other(model, df)`` with the fitted model and the
        ``features`` columns of the rows to compute; returns one value per
        row.
    return_type : DataType
        The type of the values ``other`` returns.
    name_infix : str
        Part of the generated UDF names, such as ``"predict"``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=other,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


# Begin specific deferred
@_introspectable_curry
def deferred_fit_transform(
    expr,
    features,
    fit,
    other,
    return_type,
    target=None,
    name_infix="transform",
    cache=None,
):
    """Fit with ``fit`` on ``expr`` and apply ``other`` to the model, deferred.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    fit : callable
        Called as ``fit(df[features])``, or ``fit(df[features],
        df[target])`` when ``target`` is given; returns the fitted model.
    other : callable
        Called as ``other(model, df)`` with the fitted model and the
        ``features`` columns of the rows to compute; returns one value per
        row.
    return_type : DataType
        The type of the values ``other`` returns.
    target : str or None
        A column passed to ``fit`` after the features, if the estimator
        takes one.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit,
        other=other,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_predict(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix=ResponseMethod.PREDICT,
    cache=None,
):
    """Fit a scikit-learn estimator on ``expr`` and predict with it, deferred.

    The same as ``deferred_fit_predict_sklearn``.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of the predicted column, such as ``dt.float64``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=predict_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_transform_sklearn(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix="transformed",
    cache=None,
):
    """Fit a scikit-learn transformer on ``expr`` and transform with it, deferred.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of one row of what ``transform`` returns, such as
        ``dt.Array(dt.float64)``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=transform_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_predict_sklearn(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix=ResponseMethod.PREDICT,
    cache=None,
):
    """Fit a scikit-learn estimator on ``expr`` and predict with it, deferred.

    Nothing runs when this is called. The fit happens once, on every row of
    ``expr``, when an expression that uses the model is executed.

    Any argument may be given first and the rest later: a call with some
    arguments returns a function that takes the others.

    Parameters
    ----------
    expr : ir.Table
        The training rows. Filter it to the rows to fit on before passing it.
    target : str
        The column to predict.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The estimator class, such as ``sklearn.linear_model.Ridge``. It is
        built as ``cls(**dict(params))``, then ``fit(expr[features],
        expr[target])``, then ``predict``.
    return_type : DataType
        The type of the predicted column, such as ``dt.float64``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the predicted column for the rows of
        any table ``t`` that has the ``features`` columns, such as rows held
        out from ``expr``. ``.deferred_model`` is the fitted model, pickled.

    Examples
    --------
    >>> import xorq.api as xo
    >>> import xorq.expr.datatypes as dt
    >>> from sklearn.linear_model import Ridge
    >>> t = xo.memtable(
    ...     {"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, None]}
    ... )
    >>> known, unknown = t.filter(t.y.notnull()), t.filter(t.y.isnull())
    >>> fitted = xo.deferred_fit_predict_sklearn(
    ...     expr=known,
    ...     target="y",
    ...     features=("x",),
    ...     cls=Ridge,
    ...     return_type=dt.float64,
    ...     params=(("alpha", 0.0),),
    ... )
    >>> scored = unknown.mutate(guess=fitted.deferred_other.on_expr(unknown))
    >>> round(scored.execute().guess.item(), 6)
    8.0
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=predict_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_predict_proba_sklearn(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix=ResponseMethod.PREDICT_PROBA,
    cache=None,
):
    """Fit a scikit-learn classifier on ``expr`` and predict probabilities, deferred.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of one row's probabilities, one per class, such as
        ``dt.Array(dt.float64)``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=predict_proba_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_decision_function_sklearn(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix=ResponseMethod.DECISION_FUNCTION,
    cache=None,
):
    """Fit a scikit-learn estimator on ``expr`` and score with it, deferred.

    The scores are the fitted model's ``decision_function``.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of one row's scores, always a list (one score for a
        binary classifier), such as ``dt.Array(dt.float64)``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=decision_function_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_feature_importances_sklearn(
    expr,
    target,
    features,
    cls,
    return_type,
    params=(),
    name_infix="feature_importances_",
    cache=None,
):
    """Fit a scikit-learn estimator on ``expr`` and give its importances, deferred.

    The computed values are the fitted model's ``feature_importances_`` as
    a single list, in one row, whatever rows it is given.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    target : str
        The column to fit against.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of the list, such as ``dt.Array(dt.float64)``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=target,
        features=features,
        fit=fit_sklearn(cls=cls, params=params),
        other=feature_importances_sklearn,
        return_type=return_type,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_transform_series_sklearn(
    expr, col, cls, return_type, params=(), name="transformed", cache=None
):
    """Fit a scikit-learn transformer on one column and transform it, deferred.

    For transformers that take a single column, such as ``TfidfVectorizer``.
    Each row's result is a list: ``transform(...).toarray()`` row by row.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    col : str
        The column to fit on and transform.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    return_type : DataType
        The type of one row's list, such as ``dt.Array(dt.float64)``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name : str
        Part of the generated UDF names.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has ``col``. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=None,
        features=(col,),
        fit=fit_sklearn_series(col=col, cls=cls, params=params),
        other=transform_sklearn_series(col=col),
        return_type=return_type,
        name_infix=name,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_transform_series_sklearn_encoded(
    expr, col, cls, params=(), name="transformed_encoded", cache=None
):
    """Fit a scikit-learn transformer on one column and transform it, deferred.

    Like ``deferred_fit_transform_series_sklearn``, but each row is a list of
    ``{key, value}`` structs named by the transformer's output features, so
    the type is fixed before the fit.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    col : str
        The column to fit on and transform.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    name : str
        Part of the generated UDF names.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has ``col``. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        target=None,
        features=(col,),
        fit=fit_sklearn_series(col=col, cls=cls, params=params),
        other=transform_sklearn_series_kv(col=col),
        return_type=KV_ENCODED_TYPE,
        name_infix=name,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_transform_sklearn_struct(
    expr, features, cls, params=(), target=None, name_infix="transformed", cache=None
):
    """Fit a scikit-learn transformer on ``expr`` and transform with it, deferred.

    Each row's result is a struct with one field per output column. The
    fields are worked out now, from an unfitted ``cls(**dict(params))``.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    target : str or None
        A column passed to ``fit`` after the features, if the estimator
        takes one.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    structer = Structer.from_instance_expr(cls(**dict(params)), expr, features=features)
    return DeferredFitOther(
        expr=expr,
        features=list(features),
        fit=fit_sklearn_args(cls=cls, params=params),
        other=transform_sklearn_struct(structer.get_convert_array()),
        return_type=structer.return_type,
        target=target,
        name_infix=name_infix,
        cache=cache,
    )


@_introspectable_curry
def deferred_fit_transform_sklearn_encoded(
    expr,
    features,
    cls,
    params=(),
    target=None,
    name_infix="transformed_encoded",
    cache=None,
):
    """Fit a scikit-learn transformer on ``expr`` and transform with it, deferred.

    Each row is a list of ``{key, value}`` structs named by the transformer's
    ``get_feature_names_out()``, so the type is fixed before the fit.

    Parameters
    ----------
    expr : ir.Table
        The training rows. The fit runs once, on every row, when an
        expression that uses the result is executed.
    features : tuple of str
        The input columns, in the order the estimator sees them. Pass them
        explicitly: when empty, every column of ``expr`` is used, ``target``
        included.
    cls : type
        The scikit-learn estimator class, built as ``cls(**dict(params))``.
    params : tuple of (str, value) pairs
        Settings for ``cls``, such as ``(("alpha", 1.0),)``. Each value is
        passed to ``cls`` as given.
    target : str or None
        A column passed to ``fit`` after the features, if the estimator
        takes one.
    name_infix : str
        Part of the generated UDF names. Change it only to tell two models
        apart that share ``cls`` and ``params``.
    cache : Cache or None
        Where to keep the fitted model, so that executing again does not refit.

    Returns
    -------
    DeferredFitOther
        ``.deferred_other.on_expr(t)`` is the computed column for the rows of
        any table ``t`` that has the ``features`` columns. ``.deferred_model``
        is the fitted model, pickled.

    See ``deferred_fit_predict_sklearn`` for an example.
    """
    return DeferredFitOther(
        expr=expr,
        features=list(features),
        fit=fit_sklearn_args(cls=cls, params=params),
        other=kv_encode_output,
        return_type=KV_ENCODED_TYPE,
        target=target,
        name_infix=name_infix,
        cache=cache,
    )
