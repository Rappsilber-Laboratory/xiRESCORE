from sklearn.base import ClassifierMixin
from sklearn import preprocessing, impute
import polars as pl

from xirescore.feature_extracting import get_features
from xirescore.imputing import InfImputer, InfScaler


def get_transformers(df: pl.DataFrame, ranges: dict[str, (float, float)], options: dict):
    """
    Normalize the features and drop NaN-values if necessary.
    """
    filter_nan = options['rescoring']['imputer'] is None
    features = get_features(df, options, filter_nan)
    df_features = df.select(features)
    resolved_ranges = []
    for f in features:
        if f in ranges:
            resolved_ranges.append(ranges[f])
        else:
            vals = df[f].cast(pl.Float64).drop_nulls()
            vals = vals.filter(vals.is_finite())
            if len(vals) > 0:
                resolved_ranges.append((float(vals.min()), float(vals.max())))
            else:
                resolved_ranges.append((0.0, 1.0))
    ranges = resolved_ranges

    Scaler: ClassifierMixin.__class__ = getattr(preprocessing, options['rescoring']['scaler'])
    scaler_options = options['rescoring']['scaler_params']

    imputer = None
    if options['rescoring']['imputer'] is not None:
        # Impute missing feature values
        imputer_class = getattr(impute, options['rescoring']['imputer'])
        imputer = imputer_class(
            **options['rescoring']['imputer_kwargs']
        )
        imputer = InfImputer(
            imputer,
            ranges
        )
        imputer.fit(
            df_features
        )

    scaler = InfScaler(
        Scaler(**scaler_options),
        ranges
    )
    scaler.fit(df_features)

    return imputer, scaler, features
