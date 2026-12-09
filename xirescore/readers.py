"""
Readers for data inputs
"""
import random
from math import ceil
from typing import Union
from collections.abc import Sequence

import numpy as np
import pandas as pd
import polars as pl
from fastparquet import ParquetFile as FPParquetFile


def read_spectra_ids(path, spectra_cols=None, schema_overrides={}) -> list[int]:
    if type(path) in [pd.DataFrame, pl.DataFrame]:
        df = pl.DataFrame(path)
        return df.select(pl.struct(spectra_cols).hash())\
            .unique() \
            .to_series().to_list()

    file_type = get_source_type(path)

    if spectra_cols is None:
        raise ValueError('Filetype {file_type} requires parameter `spectra_cols`!')

    if file_type == 'csv':
        return pl.scan_csv(
                path,
                ignore_errors=True,
                null_values=['∞', '-∞'],
                schema_overrides=schema_overrides,
            ).select(pl.struct(spectra_cols).hash()) \
            .unique() \
            .collect().to_series().to_list()
    if file_type == 'tsv':
        return pl.scan_csv(
                path,
                separator='\t',
                ignore_errors=True,
                null_values=['∞', '-∞'],
                schema_overrides=schema_overrides,
            ).select(pl.struct(spectra_cols).hash()) \
            .unique() \
            .collect().to_series().to_list()
    if file_type == 'parquet':
        return pl.scan_parquet(path) \
            .select(pl.struct(spectra_cols).hash()) \
            .unique() \
            .collect().to_series().to_list()


def clean_int128(df: pl.DataFrame) -> pl.DataFrame:
    cast_dict = {}
    for c, dtype in zip(df.columns, df.dtypes):
        if dtype in (pl.Int128, pl.UInt128):
            try:
                df.select(pl.col(c).cast(pl.Int64))
                cast_dict[c] = pl.Int64
            except Exception:
                cast_dict[c] = pl.Float64
    if cast_dict:
        df = df.cast(cast_dict)
    return df


def _resolve_col_name(col_spec, available_cols):
    if isinstance(col_spec, (list, tuple)):
        for c in col_spec:
            if c in available_cols:
                return c
        return col_spec[0]
    return col_spec


def read_spectra_range(input: Union[str, pd.DataFrame],
                       spectra_from: int,
                       spectra_to: int,
                       spectra_cols: Sequence = None,
                       sequence_p2_col='sequence_p2',
                       only_pairs=True,
                       schema_overrides={}):
    # Convert pandas to polars
    if type(input) is pd.DataFrame:
        input = pl.DataFrame(input)
    # Handle input DF
    if type(input) is pl.DataFrame:
        filters = (
            (pl.struct(spectra_cols).hash() >= spectra_from) &
            (pl.struct(spectra_cols).hash() <= spectra_to)
        )
        if only_pairs:
            seq2 = _resolve_col_name(sequence_p2_col, input.columns)
            filters &= pl.col(seq2).is_not_null()
            filters &= pl.col(seq2) != ''
        return clean_int128(input.filter(filters))
    # Handle input path
    file_type = get_source_type(input)
    if file_type == 'csv':
        df = read_spectra_range_csv(
            input,
            spectra_from,
            spectra_to,
            spectra_cols=spectra_cols,
            sequence_p2_col=sequence_p2_col,
            only_pairs=only_pairs,
            schema_overrides=schema_overrides,
        )
    elif file_type == 'tsv':
        df = read_spectra_range_csv(
            input,
            spectra_from,
            spectra_to,
            sep='\t',
            spectra_cols=spectra_cols,
            sequence_p2_col=sequence_p2_col,
            only_pairs=only_pairs,
            schema_overrides=schema_overrides,
        )
    elif file_type == 'parquet':
        df = read_spectra_range_parquet(
            input,
            spectra_from,
            spectra_to,
            spectra_cols=spectra_cols,
            sequence_p2_col=sequence_p2_col,
            only_pairs=only_pairs,
        )
    return clean_int128(df)


def read_spectra_range_parquet(path,
                               spectra_from,
                               spectra_to,
                               spectra_cols: Sequence,
                               sequence_p2_col='sequence_p2',
                               only_pairs=True):
    # Filters for spectrum columns
    df = pl.scan_parquet(path)
    # Generate filters
    filters = (
        (pl.struct(spectra_cols).hash() >= spectra_from) &
        (pl.struct(spectra_cols).hash() <= spectra_to)
    )
    # Filter out linear matches
    if only_pairs:
        seq2 = _resolve_col_name(sequence_p2_col, df.collect_schema().names())
        filters &= pl.col(seq2).is_not_null()
        filters &= pl.col(seq2) != ''
    return df.filter(filters).collect()


def read_spectra_range_csv(path,
                           spectra_from,
                           spectra_to,
                           spectra_cols: Sequence,
                           sequence_p2_col='sequence_p2',
                           only_pairs=True,
                           sep=',',
                           schema_overrides={}):
    # Filters for spectrum columns
    df = pl.scan_csv(
        path,
        separator=sep,
        ignore_errors=True,
        null_values=['∞', '-∞'],
        schema_overrides=schema_overrides,
    )
    # Generate filters
    filters = (
        (pl.struct(spectra_cols).hash() >= spectra_from) &
        (pl.struct(spectra_cols).hash() <= spectra_to)
    )
    # Filter out linear matches
    if only_pairs:
        seq2 = _resolve_col_name(sequence_p2_col, df.collect_schema().names())
        filters &= pl.col(seq2).is_not_null()
        filters &= pl.col(seq2) != ''
    return df.filter(filters).collect()


def get_source_type(path: str):
    if path.lower().endswith('.parquet') or path.lower().endswith('.parquet/'):
        return 'parquet'
    if path.lower().endswith('.tsv') or path.lower().endswith('.tab'):
        return 'tsv'
    if path.lower().endswith('.csv'):
        return 'csv'
    if len(path.split('.')) > 2:
        ext2 = path.split('.')[-2].lower()
        if ext2 == 'csv':
            return 'csv'
        if ext2 == 'tab' or ext2 == 'tsv':
            return 'tsv'
    raise ValueError(f'Unknown file type of {path}')


def read_sample(input_data,
                sample=1_000_000,
                top_ranking_col='top_ranking',
                sequence_p2_col='sequence_p2',
                only_top_ranking=False,
                only_pairs=True,
                schema_overrides={}) -> pl.DataFrame:
    if type(input_data) is pd.DataFrame:
        input_data = pl.DataFrame(input_data)
    if type(input_data) is pl.DataFrame:
        scan_filter = pl.lit(True)
        if only_top_ranking and top_ranking_col in input_data.collect_schema().names():
            scan_filter &= pl.col(top_ranking_col).cast(pl.Boolean)
        if only_pairs:
            seq2 = _resolve_col_name(sequence_p2_col, input_data.collect_schema().names())
            scan_filter &= pl.col(seq2).is_not_null()
            scan_filter &= pl.col(seq2) != ''
        sample_min = min(
            len(input_data.filter(scan_filter)),
            sample
        )
        return clean_int128(input_data.filter(scan_filter).sample(sample_min))
    file_type = get_source_type(input_data)
    if file_type == 'csv':
        df = read_sample_csv(
            input_data,
            sample=sample,
            top_ranking_col=top_ranking_col,
            sequence_p2_col=sequence_p2_col,
            only_top_ranking=only_top_ranking,
            only_pairs=only_pairs,
            schema_overrides=schema_overrides,
        )
    elif file_type == 'tsv':
        df = read_sample_csv(
            input_data,
            sep='\t',
            sample=sample,
            top_ranking_col=top_ranking_col,
            only_top_ranking=only_top_ranking,
            sequence_p2_col=sequence_p2_col,
            only_pairs=only_pairs,
            schema_overrides=schema_overrides,
        )
    elif file_type == 'parquet':
        df = read_sample_parquet(
            input_data,
            sample=sample,
            sequence_p2_col=sequence_p2_col,
            only_top_ranking=only_top_ranking,
            top_ranking_col=top_ranking_col,
            only_pairs=only_pairs,
        )
    return clean_int128(df)


def read_sample_parquet(path: str,
                        sample: int,
                        top_ranking_col='top_ranking',
                        sequence_p2_col='sequence_p2',
                        batch_size=500_000,
                        only_top_ranking=False,
                        only_pairs=True,
                        random_state=random.randint(0, 2**32-1)):
    df_scan = pl.scan_parquet(path)

    scan_filter = pl.lit(True)
    if only_top_ranking and top_ranking_col in df_scan.columns:
        scan_filter &= pl.col(top_ranking_col).cast(pl.Boolean)
    if only_pairs:
        seq2 = _resolve_col_name(sequence_p2_col, df_scan.collect_schema().names())
        scan_filter &= pl.col(seq2).is_not_null()
        scan_filter &= pl.col(seq2) != ''

    df_scan = df_scan.filter(scan_filter)

    n_total = df_scan.select(pl.count()).collect().item()
    every_nth = ceil(n_total / sample)

    return df_scan.gather_every(every_nth).collect()


def read_sample_csv(path,
                    sample,
                    sep=',',
                    top_ranking_col='top_ranking',
                    sequence_p2_col='sequence_p2',
                    only_pairs=True,
                    only_top_ranking=False,
                    schema_overrides={}):
    df_scan = pl.scan_csv(
        path,
        separator=sep,
        ignore_errors=True,
        null_values=['∞', '-∞'],
        schema_overrides=schema_overrides
    )

    scan_filter = pl.lit(True)
    if only_top_ranking and top_ranking_col in df_scan.collect_schema().names():
        scan_filter &= pl.col(top_ranking_col).cast(pl.Boolean)
    if only_pairs:
        seq2 = _resolve_col_name(sequence_p2_col, df_scan.collect_schema().names())
        scan_filter &= pl.col(seq2).is_not_null()
        scan_filter &= pl.col(seq2) != ''

    df_scan = df_scan.filter(scan_filter)
    n_total = df_scan.select(pl.count()).collect().item()
    every_nth = ceil(n_total / sample)

    return df_scan.gather_every(every_nth).collect()

def _scan_lazy(path, schema_overrides={}) -> pl.LazyFrame:
    if not isinstance(path, str):
        return pl.LazyFrame(path)
    file_type = get_source_type(path)
    if file_type == 'csv':
        return pl.scan_csv(
            path,
            separator=',',
            ignore_errors=True,
            null_values=['∞', '-∞'],
            schema_overrides=schema_overrides
        )
    if file_type == 'tsv':
        return pl.scan_csv(
            path,
            separator='\t',
            ignore_errors=True,
            null_values=['∞', '-∞'],
            schema_overrides=schema_overrides
        )
    if file_type == 'parquet':
        return pl.scan_parquet(path)
    raise ValueError(f"Unkown file type: {file_type}")


def read_protein_highscores(path,
                            protein_p1_col: str,
                            protein_p2_col: str,
                            score_col: str,
                            decoy_adjunct: str = 'REV_',
                            sequence_p2_col=None,
                            only_pairs: bool = True,
                            schema_overrides={}) -> dict[str, float]:
    """Compute max native score per canonical (decoy-stripped) protein accession."""
    df_scan = _scan_lazy(path, schema_overrides=schema_overrides)
    schema = df_scan.collect_schema()
    if only_pairs and sequence_p2_col is not None:
        seq2 = _resolve_col_name(sequence_p2_col, schema.names())
        if seq2 in schema:
            df_scan = df_scan.filter(
                pl.col(seq2).is_not_null() & (pl.col(seq2) != '')
            )

    def _per_col(col_name: str) -> pl.LazyFrame:
        expr = pl.col(col_name)
        if schema[col_name] == pl.String:
            expr = expr.str.split(';')
        if decoy_adjunct:
            expr = expr.list.eval(
                pl.element().str.replace_all(decoy_adjunct, '').str.strip_chars()
            )
        return (
            df_scan
            .select(
                expr.alias('protein'),
                pl.col(score_col).cast(pl.Float64).alias('_score'),
            )
            .explode('protein', empty_as_null=True)
            .filter(pl.col('protein').is_not_null() & (pl.col('protein') != ''))
        )

    res = (
        pl.concat([_per_col(protein_p1_col), _per_col(protein_p2_col)])
        .group_by('protein')
        .agg(pl.col('_score').max().alias('highscore'))
        .collect()
    )
    return dict(zip(res['protein'].to_list(), res['highscore'].to_list()))


def read_value_ranges(path,
                      columns=[],
                      schema_overrides={}) -> dict[str, tuple[float, float]]:
    df_scan = _scan_lazy(path, schema_overrides=schema_overrides)

    if len(columns) > 0:
        existing_cols = [c for c in df_scan.collect_schema().names() if c in columns]
        df_scan = df_scan.select(existing_cols)
        columns = existing_cols
    else:
        df_scan = df_scan.select(pl.selectors.numeric(), pl.col(bool))
        columns = df_scan.select(pl.all().first()).collect().columns


    df_scan = df_scan.select(
        pl.all().cast(pl.Float64).replace(
            [-np.inf, np.inf], [None, None]
        )
    ).select(
        pl.all().max().name.suffix('_max'),
        pl.all().min().name.suffix('_min'),
    ).fill_null(0)

    df = df_scan.collect()

    return {
        c: (df[f"{c}_min"][0], df[f"{c}_max"][0])
        for c in columns
    }
