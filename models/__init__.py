"""Candidate recommendation models. Every model implements eval_harness.ModelInterface."""


def raw_data_path(explicit, name):
    """
    `explicit` if given, else <TEAM24_DATA_DIR>/raw/<name> from pipeline/config.py.

    Imported lazily and only by train-time loaders, so serving (which only
    calls load/recommend) works in an image without the pipeline package.
    """
    if explicit:
        return explicit
    from pipeline.config import raw_path
    return raw_path(name)
