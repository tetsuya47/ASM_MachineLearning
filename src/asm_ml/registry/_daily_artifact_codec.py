"""Non-executable, fixed-type JSON codec for fitted synthetic Daily pipelines.

Only prediction state is retained. The decoder never calls ``fit`` and cannot
resolve a class, module, dtype or callable supplied by an artifact. Reconstructed
objects are for inference, not continued training. The enclosing artifact store
must verify its manifest, checksum, provenance and exact runtime versions first.
"""

from math import isfinite, isnan, prod

from asm_ml.core.errors import ContractError


_VERSION = "1.0.0"
_SUPPORTED_VERSIONS = ("1.0.0", "1.1.0")
_MAX_ELEMENTS = 2_000_000
_MAX_NODES = 100_000
_MAX_FEATURES = 512
_KINDS = ("logistic_regression", "knn", "decision_tree", "random_forest", "gradient_boosting", "extra_trees", "hist_gradient_boosting")
_DTYPES = ("float64", "float32", "int64", "int32", "uint32", "uint8")
_NODE_FIELDS = ("left_child", "right_child", "feature", "threshold", "impurity",
                "n_node_samples", "weighted_n_node_samples", "missing_go_to_left")
_HGB_NODE_FIELDS = ("value", "count", "feature_idx", "num_threshold", "missing_go_to_left",
                    "left", "right", "gain", "depth", "is_leaf", "bin_threshold", "is_categorical", "bitset_idx")


def _bad(message="The artifact contains invalid or unsupported fitted state."):
    raise ContractError("ARTIFACT_STATE_INVALID", message)


def _imports():
    try:
        import numpy as np
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier, KDTree, BallTree
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, _tree
        from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
        from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
        from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
        from sklearn.dummy import DummyClassifier
        from sklearn._loss.loss import HalfBinomialLoss
    except ImportError:
        raise ContractError("ARTIFACT_DEPENDENCY_UNAVAILABLE", "The fixed Daily artifact runtime is unavailable.") from None
    return (np, Pipeline, SimpleImputer, StandardScaler, LogisticRegression,
            KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier,
            GradientBoostingClassifier, DecisionTreeRegressor, _tree, KDTree,
            BallTree, DummyClassifier, HalfBinomialLoss,
            ExtraTreesClassifier, HistGradientBoostingClassifier, _BinMapper, TreePredictor)


def _keys(value, names):
    if type(value) is not dict or set(value) != set(names):
        _bad()


def _integer(value, low, high):
    if type(value) is not int or not low <= value <= high:
        _bad()
    return value


def _number(value, *, positive=False):
    try:
        valid = type(value) in (int, float) and isfinite(value) and (not positive or value > 0)
    except (ValueError, OverflowError, TypeError):
        valid = False
    if not valid:
        _bad()
    return float(value)


class _Budget:
    def __init__(self):
        self.remaining = _MAX_ELEMENTS

    def use(self, count):
        if type(count) is not int or count < 1 or count > self.remaining:
            _bad("The artifact exceeds its bounded fitted-state size.")
        self.remaining -= count


def _encode_array(value, np, budget):
    if type(value) is not np.ndarray or str(value.dtype) not in _DTYPES or value.ndim > 3:
        _bad()
    budget.use(int(value.size))
    if not np.isfinite(value).all():
        _bad()
    return {"dtype": str(value.dtype), "shape": list(value.shape), "data": value.reshape(-1).tolist()}


def _decode_array(value, np, budget, *, shape=None, integer=False):
    _keys(value, ("dtype", "shape", "data"))
    dtype, dimensions, data = value["dtype"], value["shape"], value["data"]
    if (type(dtype) is not str or dtype not in _DTYPES or type(dimensions) is not list
            or len(dimensions) > 3 or any(type(n) is not int or n < 1 or n > _MAX_ELEMENTS for n in dimensions)):
        _bad()
    count = prod(dimensions)
    budget.use(count)
    if shape is not None and tuple(dimensions) != tuple(shape):
        _bad()
    if type(data) is not list or len(data) != count:
        _bad()
    integral = dtype in ("int64", "int32", "uint32", "uint8")
    if integer and not integral:
        _bad()
    if integral:
        bounds = np.iinfo(dtype)
        if any(type(item) is not int or not bounds.min <= item <= bounds.max for item in data):
            _bad()
    else:
        maximum = float(np.finfo(dtype).max)
        for item in data:
            if abs(_number(item)) > maximum:
                _bad()
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = np.asarray(data, dtype=dtype).reshape(dimensions)
    except (TypeError, ValueError, OverflowError, FloatingPointError, RuntimeWarning, MemoryError):
        _bad()
    if not np.isfinite(result).all():
        _bad()
    return result


def _params_equal(actual, expected):
    if set(actual) != set(expected):
        _bad()
    for name, wanted in expected.items():
        found = actual[name]
        if type(wanted) is float and isnan(wanted):
            if type(found) is not float or not isnan(found):
                _bad()
        elif type(found) is not type(wanted) or found != wanted:
            _bad()


def _parameters(model, kind, runtime):
    """Validate the exact factories' parameters; encode only permitted variation."""
    _, _, _, _, logistic, knn, tree, forest, gradient, *rest = runtime
    extra_trees, hist_gb = rest[6], rest[7]
    if kind == "logistic_regression":
        parameters = {"seed": _integer(model.random_state, 0, 2**32 - 1),
                      "max_iter": _integer(model.max_iter, 1, 10_000)}
        c_val = float(model.C)
        if _number(c_val, positive=True) > 1000:
            _bad()
        if c_val != 1.0:
            parameters["C"] = c_val
        expected = logistic(solver="liblinear", random_state=parameters["seed"],
                            max_iter=parameters["max_iter"], C=model.C)
    elif kind == "knn":
        parameters = {"neighbors": _integer(model.n_neighbors, 1, 1000)}
        expected = knn(n_neighbors=parameters["neighbors"], n_jobs=1)
    elif kind == "decision_tree":
        parameters = {"seed": _integer(model.random_state, 0, 2**32 - 1),
                      "max_depth": _integer(model.max_depth, 1, 64)}
        expected = tree(random_state=parameters["seed"], max_depth=parameters["max_depth"])
    elif kind in ("random_forest", "extra_trees"):
        parameters = {"seed": _integer(model.random_state, 0, 2**32 - 1),
                      "max_depth": _integer(model.max_depth, 1, 64),
                      "estimators": _integer(model.n_estimators, 1, 512)}
        msl = _integer(model.min_samples_leaf, 1, 1000)
        if msl != 1 or kind == "extra_trees":
            parameters["min_samples_leaf"] = msl
        cls = forest if kind == "random_forest" else extra_trees
        expected = cls(random_state=parameters["seed"], max_depth=parameters["max_depth"],
                       n_estimators=parameters["estimators"], min_samples_leaf=msl, n_jobs=1)
    elif kind == "hist_gradient_boosting":
        parameters = {
            "seed": _integer(model.random_state, 0, 2**32 - 1),
            "max_iter": _integer(model.max_iter, 1, 512),
            "max_depth": _integer(model.max_depth, 1, 32),
            "learning_rate": float(model.learning_rate),
            "min_samples_leaf": _integer(model.min_samples_leaf, 1, 1000),
            "l2_regularization": float(model.l2_regularization),
        }
        if _number(parameters["learning_rate"], positive=True) > 1 or _number(parameters["l2_regularization"]) < 0:
            _bad()
        expected = hist_gb(
            random_state=parameters["seed"],
            max_iter=parameters["max_iter"],
            max_depth=parameters["max_depth"],
            learning_rate=parameters["learning_rate"],
            min_samples_leaf=parameters["min_samples_leaf"],
            l2_regularization=parameters["l2_regularization"],
            early_stopping=bool(model.early_stopping),
        )
    else:
        parameters = {"seed": _integer(model.random_state, 0, 2**32 - 1),
                      "max_depth": _integer(model.max_depth, 1, 64),
                      "estimators": _integer(model.n_estimators, 1, 512),
                      "learning_rate": model.learning_rate,
                      "min_samples_leaf": _integer(model.min_samples_leaf, 1, 1000)}
        sub_val = float(model.subsample)
        if _number(sub_val, positive=True) > 1.0:
            _bad()
        if sub_val != 1.0:
            parameters["subsample"] = sub_val
        # GradientBoostingConfig explicitly accepts integer 1. Preserve that
        # declared scalar type instead of changing it before exact checks.
        if _number(parameters["learning_rate"], positive=True) > 1:
            _bad()
        expected = gradient(loss="log_loss", random_state=parameters["seed"],
                            n_estimators=parameters["estimators"], max_depth=parameters["max_depth"],
                            learning_rate=parameters["learning_rate"],
                            min_samples_leaf=parameters["min_samples_leaf"],
                            n_iter_no_change=None, subsample=model.subsample)
    _params_equal(model.get_params(deep=False), expected.get_params(deep=False))
    return parameters


def _new_model(kind, parameters, runtime):
    _, _, _, _, logistic, knn, tree, forest, gradient, *rest = runtime
    extra_trees, hist_gb = rest[6], rest[7]
    if kind == "logistic_regression":
        allowed = {"seed", "max_iter", "C"}
        if not {"seed", "max_iter"}.issubset(parameters) or not set(parameters).issubset(allowed):
            _bad()
        seed = _integer(parameters["seed"], 0, 2**32 - 1)
        max_iter = _integer(parameters["max_iter"], 1, 10_000)
        c_val = _number(parameters.get("C", 1.0), positive=True)
        if c_val > 1000:
            _bad()
        return logistic(solver="liblinear", random_state=seed, max_iter=max_iter, C=c_val)
    if kind == "knn":
        _keys(parameters, ("neighbors",))
        return knn(n_neighbors=_integer(parameters["neighbors"], 1, 1000), n_jobs=1)
    if kind == "decision_tree":
        _keys(parameters, ("seed", "max_depth"))
        return tree(random_state=_integer(parameters["seed"], 0, 2**32 - 1),
                    max_depth=_integer(parameters["max_depth"], 1, 64))
    if kind in ("random_forest", "extra_trees"):
        allowed = {"seed", "max_depth", "estimators", "min_samples_leaf"}
        if not {"seed", "max_depth", "estimators"}.issubset(parameters) or not set(parameters).issubset(allowed):
            _bad()
        seed = _integer(parameters["seed"], 0, 2**32 - 1)
        max_depth = _integer(parameters["max_depth"], 1, 64)
        estimators = _integer(parameters["estimators"], 1, 512)
        msl = _integer(parameters.get("min_samples_leaf", 1), 1, 1000)
        cls = forest if kind == "random_forest" else extra_trees
        return cls(random_state=seed, max_depth=max_depth, n_estimators=estimators, min_samples_leaf=msl, n_jobs=1)
    if kind == "hist_gradient_boosting":
        _keys(parameters, ("seed", "max_iter", "max_depth", "learning_rate", "min_samples_leaf", "l2_regularization"))
        seed = _integer(parameters["seed"], 0, 2**32 - 1)
        max_iter = _integer(parameters["max_iter"], 1, 512)
        max_depth = _integer(parameters["max_depth"], 1, 32)
        lr = _number(parameters["learning_rate"], positive=True)
        msl = _integer(parameters["min_samples_leaf"], 1, 1000)
        l2 = _number(parameters["l2_regularization"])
        if lr > 1 or l2 < 0:
            _bad()
        return hist_gb(random_state=seed, max_iter=max_iter, max_depth=max_depth,
                       learning_rate=lr, min_samples_leaf=msl, l2_regularization=l2, early_stopping=False)
    allowed = {"seed", "max_depth", "estimators", "learning_rate", "min_samples_leaf", "subsample"}
    if not {"seed", "max_depth", "estimators", "learning_rate", "min_samples_leaf"}.issubset(parameters) or not set(parameters).issubset(allowed):
        _bad()
    seed = _integer(parameters["seed"], 0, 2**32 - 1)
    max_depth = _integer(parameters["max_depth"], 1, 64)
    estimators = _integer(parameters["estimators"], 1, 512)
    lr = _number(parameters["learning_rate"], positive=True)
    msl = _integer(parameters["min_samples_leaf"], 1, 1000)
    sub = _number(parameters.get("subsample", 1.0), positive=True)
    if lr > 1 or sub > 1.0:
        _bad()
    return gradient(loss="log_loss", random_state=seed, max_depth=max_depth,
                    n_estimators=estimators, learning_rate=lr,
                    min_samples_leaf=msl, n_iter_no_change=None, subsample=sub)


def _tree_payload(tree, feature_count, classes, runtime, budget):
    np = runtime[0]
    native = runtime[10]
    if type(tree) is not native.Tree or tree.n_features != feature_count or tree.n_outputs != 1:
        _bad()
    state = tree.__getstate__()
    nodes, values = state["nodes"], state["values"]
    if tuple(nodes.dtype.names or ()) != _NODE_FIELDS or nodes.dtype != native.NODE_DTYPE:
        _bad()
    payload = {"node_count": int(state["node_count"]), "max_depth": int(state["max_depth"]),
               "nodes": {name: _encode_array(nodes[name], np, budget) for name in _NODE_FIELDS},
               "values": _encode_array(values, np, budget)}
    # Use the same pure checks before saving and before native reconstruction.
    _checked_tree_state(payload, feature_count, classes, runtime, _Budget())
    return payload


def _checked_tree_state(payload, feature_count, classes, runtime, budget):
    np = runtime[0]
    _keys(payload, ("node_count", "max_depth", "nodes", "values"))
    count = _integer(payload["node_count"], 1, _MAX_NODES)
    depth = _integer(payload["max_depth"], 0, 64)
    _keys(payload["nodes"], _NODE_FIELDS)
    columns = {name: _decode_array(payload["nodes"][name], np, budget, shape=(count,),
                                   integer=name in ("left_child", "right_child", "feature", "n_node_samples", "missing_go_to_left"))
               for name in _NODE_FIELDS}
    values = _decode_array(payload["values"], np, budget, shape=(count, 1, classes))
    if values.dtype != np.dtype("float64"):
        _bad()
    if ((columns["n_node_samples"] < 1).any() or (columns["weighted_n_node_samples"] <= 0).any()
            or not np.isin(columns["missing_go_to_left"], (0, 1)).all()
            or classes == 2 and ((values < 0).any() or (values > 1).any()
                                 or not np.allclose(values.sum(axis=2), 1.0, rtol=0, atol=1e-12))):
        _bad()
    seen, stack, actual_depth = set(), [(0, 0)], 0
    while stack:
        index, level = stack.pop()
        if index in seen or not 0 <= index < count or level > 64:
            _bad()
        seen.add(index)
        actual_depth = max(actual_depth, level)
        left, right = int(columns["left_child"][index]), int(columns["right_child"][index])
        if left == right == -1:
            if int(columns["feature"][index]) != -2:
                _bad()
        elif (left < 0 or right < 0 or left == right or left >= count or right >= count
              or not 0 <= int(columns["feature"][index]) < feature_count):
            _bad()
        else:
            stack.extend(((right, level + 1), (left, level + 1)))
    if len(seen) != count or actual_depth != depth:
        _bad()
    # The dtype comes exclusively from the installed fixed sklearn runtime.
    nodes = np.empty(count, dtype=runtime[10].NODE_DTYPE)
    for name in _NODE_FIELDS:
        expected = nodes.dtype.fields[name][0]
        if columns[name].dtype != expected:
            _bad()
        nodes[name] = columns[name]
    return {"node_count": count, "max_depth": depth, "nodes": nodes, "values": values}


def _restore_tree(payload, feature_count, classes, runtime, budget):
    np, native = runtime[0], runtime[10]
    state = _checked_tree_state(payload, feature_count, classes, runtime, budget)
    tree = native.Tree(feature_count, np.asarray([classes], dtype=np.intp), 1)
    tree.__setstate__(state)
    return tree


def _tree_estimator(payload, feature_count, classes, runtime, budget):
    np, classifier, regressor = runtime[0], runtime[6], runtime[9]
    result = classifier() if classes == 2 else regressor()
    result.n_features_in_, result.n_outputs_, result.max_features_ = feature_count, 1, feature_count
    if classes == 2:
        result.classes_, result.n_classes_ = np.asarray([0, 1], dtype=np.int64), 2
    result.tree_ = _restore_tree(payload, feature_count, classes, runtime, budget)
    return result


def _encode_model(model, kind, feature_count, runtime, budget):
    np = runtime[0]
    if (type(model.classes_) is not np.ndarray or str(model.classes_.dtype) not in ("int64", "int32")
            or not np.array_equal(model.classes_, (0, 1))):
        _bad()
    parameters = _parameters(model, kind, runtime)
    if kind in ("decision_tree", "random_forest", "gradient_boosting", "extra_trees") and model.n_classes_ != 2:
        _bad()
    if kind in ("decision_tree", "random_forest", "extra_trees") and model.n_outputs_ != 1:
        _bad()
    result = {"parameters": parameters}
    if kind == "logistic_regression":
        result.update(coef=_encode_array(model.coef_, np, budget),
                      intercept=_encode_array(model.intercept_, np, budget),
                      n_iter=_encode_array(model.n_iter_, np, budget))
    elif kind == "knn":
        if (model.effective_metric_ != "euclidean" or model.effective_metric_params_ != {}
                or model.outputs_2d_ is not False or model._fit_method not in ("brute", "kd_tree", "ball_tree")):
            _bad()
        if type(model._fit_X) is not np.ndarray or model._fit_X.ndim != 2 or model.n_samples_fit_ != len(model._fit_X):
            _bad()
        if model._fit_method == "brute":
            if model._tree is not None:
                _bad()
        elif (type(model._tree) is not runtime[11 if model._fit_method == "kd_tree" else 12]
              or not np.array_equal(np.asarray(model._tree.data), model._fit_X)):
            _bad()
        result.update(fit_method=model._fit_method, X=_encode_array(model._fit_X, np, budget),
                      y=_encode_array(model._y, np, budget))
    elif kind == "decision_tree":
        result["tree"] = _tree_payload(model.tree_, feature_count, 2, runtime, budget)
    elif kind in ("random_forest", "extra_trees"):
        if type(model.estimators_) is not list or len(model.estimators_) != parameters["estimators"]:
            _bad()
        result["trees"] = []
        for estimator in model.estimators_:
            result["trees"].append(_tree_payload(estimator.tree_, feature_count, 2, runtime, budget))
    elif kind == "hist_gradient_boosting":
        if model.n_trees_per_iteration_ != 1 or len(model._predictors) < 1:
            _bad()
        result["baseline"] = _encode_array(np.asarray(model._baseline_prediction, dtype=np.float64), np, budget)
        result["predictors"] = []
        for iter_preds in model._predictors:
            pred = iter_preds[0]
            nodes = pred.nodes
            result["predictors"].append({
                "nodes": {name: _encode_array(np.asarray(nodes[name]), np, budget) for name in _HGB_NODE_FIELDS},
            })
    else:
        if (type(model._loss) is not runtime[14] or type(model.init_) is not runtime[13]
                or model.init_.strategy != "prior" or model.init_._strategy != "prior"
                or model.init_.n_outputs_ != 1 or model.init_.n_classes_ != 2
                or not np.array_equal(model.init_.classes_, (0, 1))
                or type(model.estimators_) is not np.ndarray
                or model.estimators_.shape != (parameters["estimators"], 1)
                or model.n_trees_per_iteration_ != 1 or model.n_estimators_ != parameters["estimators"]):
            _bad()
        result["prior"] = _encode_array(model.init_.class_prior_, np, budget)
        result["trees"] = []
        for estimator in model.estimators_[:, 0]:
            if type(estimator) is not runtime[9]:
                _bad()
            result["trees"].append(_tree_payload(estimator.tree_, feature_count, 1, runtime, budget))
    return result


def _decode_model(payload, kind, feature_count, runtime, budget):
    np = runtime[0]
    fields = {"logistic_regression": ("coef", "intercept", "n_iter"),
              "knn": ("fit_method", "X", "y"), "decision_tree": ("tree",),
              "random_forest": ("trees",), "extra_trees": ("trees",),
              "hist_gradient_boosting": ("baseline", "predictors"),
              "gradient_boosting": ("prior", "trees")}
    _keys(payload, ("parameters", *fields[kind]))
    model = _new_model(kind, payload["parameters"], runtime)
    model.n_features_in_, model.classes_ = feature_count, np.asarray([0, 1], dtype=np.int64)
    if kind == "logistic_regression":
        model.coef_ = _decode_array(payload["coef"], np, budget, shape=(1, feature_count))
        model.intercept_ = _decode_array(payload["intercept"], np, budget, shape=(1,))
        model.n_iter_ = _decode_array(payload["n_iter"], np, budget, shape=(1,), integer=True)
        if model.coef_.dtype != np.dtype("float64") or model.intercept_.dtype != np.dtype("float64"):
            _bad()
        if (model.n_iter_ < 1).any() or (model.n_iter_ > model.max_iter).any():
            _bad()
    elif kind == "knn":
        method = payload["fit_method"]
        if type(method) is not str or method not in ("brute", "kd_tree", "ball_tree"):
            _bad()
        X = _decode_array(payload["X"], np, budget)
        if X.ndim != 2 or X.shape[1] != feature_count or X.dtype != np.dtype("float64"):
            _bad()
        y = _decode_array(payload["y"], np, budget, shape=(X.shape[0],), integer=True)
        if not np.isin(y, (0, 1)).all() or set(y.tolist()) != {0, 1} or model.n_neighbors > len(y):
            _bad()
        model._fit_X, model._y, model._fit_method = X, y, method
        model.n_samples_fit_, model.outputs_2d_ = len(y), False
        model.effective_metric_, model.effective_metric_params_ = "euclidean", {}
        # Rebuilding a deterministic fixed Euclidean search index is not fitting
        # an estimator or deriving anything from inference input or labels.
        model._tree = (None if method == "brute" else runtime[11 if method == "kd_tree" else 12](
            X, leaf_size=model.leaf_size, metric="euclidean"))
    elif kind == "decision_tree":
        _integer(payload["tree"]["max_depth"], 0, model.max_depth)
        model.n_classes_, model.n_outputs_, model.max_features_ = 2, 1, feature_count
        model.tree_ = _restore_tree(payload["tree"], feature_count, 2, runtime, budget)
    elif kind == "hist_gradient_boosting":
        baseline = _decode_array(payload["baseline"], np, budget, shape=(1, 1))
        preds_raw = payload["predictors"]
        if type(preds_raw) is not list or len(preds_raw) < 1:
            _bad()
        bin_mapper_cls, pred_cls = runtime[17], runtime[18]
        model.n_trees_per_iteration_ = 1
        model._loss = runtime[14]()
        model._baseline_prediction = baseline
        model.is_categorical_ = np.zeros(feature_count, dtype=bool)
        model._preprocessor = None
        model._in_fit = False
        bm = bin_mapper_cls()
        bm.n_bins_non_missing_ = np.full(feature_count, 255, dtype=np.uint32)
        bm.is_categorical_ = np.zeros(feature_count, dtype=bool)
        bm.bin_thresholds_ = [np.empty(0, dtype=np.float64) for _ in range(feature_count)]
        model._bin_mapper = bm
        from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
        model._predictors = []
        for item in preds_raw:
            _keys(item, ("nodes",))
            node_cols = item["nodes"]
            _keys(node_cols, _HGB_NODE_FIELDS)
            first = _decode_array(node_cols["value"], np, budget)
            if first.ndim != 1 or len(first) < 1:
                _bad()
            n_nodes = len(first)
            nodes_arr = np.empty(n_nodes, dtype=PREDICTOR_RECORD_DTYPE)
            nodes_arr["value"] = first
            for fname in _HGB_NODE_FIELDS:
                if fname == "value":
                    continue
                is_int = fname in ("count", "feature_idx", "missing_go_to_left", "left", "right", "depth", "is_leaf", "bin_threshold", "is_categorical", "bitset_idx")
                nodes_arr[fname] = _decode_array(node_cols[fname], np, budget, shape=(n_nodes,), integer=is_int)
            empty_bitsets = np.zeros((0, 8), dtype=np.uint32)
            model._predictors.append([pred_cls(nodes_arr, empty_bitsets, empty_bitsets)])
    else:
        trees = payload["trees"]
        if type(trees) is not list or len(trees) != model.n_estimators:
            _bad()
        for tree in trees:
            _integer(tree["max_depth"], 0, model.max_depth)
        model.n_classes_, model.n_outputs_ = 2, 1
        if kind in ("random_forest", "extra_trees"):
            model.estimators_ = [_tree_estimator(tree, feature_count, 2, runtime, budget) for tree in trees]
            model.estimator_ = runtime[6]()
        else:
            prior = _decode_array(payload["prior"], np, budget, shape=(2,))
            if (prior.dtype != np.dtype("float64") or (prior <= 0).any() or (prior >= 1).any()
                    or not np.isclose(prior.sum(), 1.0, rtol=0, atol=1e-12)):
                _bad()
            initial = runtime[13](strategy="prior")
            initial._strategy, initial.classes_ = "prior", np.asarray([0, 1], dtype=np.int64)
            initial.n_classes_, initial.n_outputs_, initial.class_prior_ = 2, 1, prior
            model.init_, model._loss = initial, runtime[14]()
            model.n_trees_per_iteration_, model.n_estimators_ = 1, len(trees)
            model.estimators_ = np.empty((len(trees), 1), dtype=object)
            for index, tree in enumerate(trees):
                model.estimators_[index, 0] = _tree_estimator(tree, feature_count, 1, runtime, budget)
            model.max_features_ = feature_count
    return model


def encode_pipeline(pipeline):
    """Return plain JSON-safe, bounded prediction state for one fixed pipeline."""
    runtime = _imports()
    np, pipeline_class, imputer_class, scaler_class = runtime[:4]
    try:
        if (type(pipeline) is not pipeline_class or type(pipeline.steps) is not list
                or tuple(name for name, _ in pipeline.steps) != ("imputer", "scaler", "model")
                or pipeline.memory is not None or pipeline.verbose is not False
                or pipeline.transform_input is not None):
            _bad()
        imputer, scaler, model = (item for _, item in pipeline.steps)
        if type(imputer) is not imputer_class or type(scaler) is not scaler_class:
            _bad()
        _params_equal(imputer.get_params(deep=False), imputer_class(strategy="median").get_params(deep=False))
        _params_equal(scaler.get_params(deep=False), scaler_class().get_params(deep=False))
        classes = (runtime[4], runtime[5], runtime[6], runtime[7], runtime[8], runtime[15], runtime[16])
        if type(model) not in classes:
            _bad()
        kind = _KINDS[classes.index(type(model))]
        feature_count = _integer(imputer.n_features_in_, 1, _MAX_FEATURES)
        if any(type(getattr(item, "n_features_in_", None)) is not int
               or item.n_features_in_ != feature_count or hasattr(item, "feature_names_in_")
               for item in (imputer, scaler, model)):
            _bad()
        if (imputer.indicator_ is not None or str(imputer._fit_dtype) != "float64"
                or str(imputer._fill_dtype) != "float64"):
            _bad()
        budget = _Budget()
        preprocessing = {"median": _encode_array(imputer.statistics_, np, budget),
                         "mean": _encode_array(scaler.mean_, np, budget),
                         "variance": _encode_array(scaler.var_, np, budget),
                         "scale": _encode_array(scaler.scale_, np, budget),
                         "samples_seen": _encode_array(np.asarray(scaler.n_samples_seen_), np, budget)}
        model_payload = _encode_model(model, kind, feature_count, runtime, budget)
        needs_v11 = (
            kind in ("extra_trees", "hist_gradient_boosting")
            or "C" in model_payload["parameters"]
            or ("min_samples_leaf" in model_payload["parameters"] and kind == "random_forest")
            or "subsample" in model_payload["parameters"]
        )
        schema_ver = "1.1.0" if needs_v11 else _VERSION
        result = {"schema_version": schema_ver, "kind": kind, "feature_count": feature_count,
                  "preprocessing": preprocessing, "model": model_payload}
        # Validate dimensions and semantics as strictly on save as on load.
        _decode_payload(result, runtime)
        return result
    except ContractError:
        raise
    except (AttributeError, TypeError, ValueError, IndexError, KeyError, OverflowError, RecursionError, MemoryError):
        _bad()


def _decode_payload(payload, runtime):
    np, pipeline_class, imputer_class, scaler_class = runtime[:4]
    _keys(payload, ("schema_version", "kind", "feature_count", "preprocessing", "model"))
    if payload["schema_version"] not in _SUPPORTED_VERSIONS or type(payload["kind"]) is not str or payload["kind"] not in _KINDS:
        _bad()
    count = _integer(payload["feature_count"], 1, _MAX_FEATURES)
    preprocessing = payload["preprocessing"]
    _keys(preprocessing, ("median", "mean", "variance", "scale", "samples_seen"))
    budget = _Budget()
    arrays = {name: _decode_array(preprocessing[name], np, budget, shape=(count,))
              for name in ("median", "mean", "variance", "scale")}
    samples = _decode_array(preprocessing["samples_seen"], np, budget)
    if (any(array.dtype != np.dtype("float64") for array in arrays.values())
            or (arrays["variance"] < 0).any() or (arrays["scale"] <= 0).any()
            or samples.shape != () or str(samples.dtype) not in ("int64", "float64")
            or (samples <= 0).any() or (samples > _MAX_ELEMENTS).any()
            or not float(samples[()]).is_integer()):
        _bad()
    imputer, scaler = imputer_class(strategy="median"), scaler_class()
    imputer.n_features_in_, imputer.statistics_, imputer.indicator_ = count, arrays["median"], None
    imputer._fit_dtype = imputer._fill_dtype = np.dtype("float64")
    scaler.n_features_in_, scaler.mean_, scaler.var_ = count, arrays["mean"], arrays["variance"]
    scaler.scale_, scaler.n_samples_seen_ = arrays["scale"], samples[()] if samples.shape == () else samples
    model = _decode_model(payload["model"], payload["kind"], count, runtime, budget)
    return pipeline_class([("imputer", imputer), ("scaler", scaler), ("model", model)])


def decode_pipeline(payload):
    """Reconstruct only fixed fitted prediction objects, without invoking fit."""
    try:
        return _decode_payload(payload, _imports())
    except ContractError:
        raise
    except (AttributeError, TypeError, ValueError, IndexError, KeyError, OverflowError, RecursionError, MemoryError):
        _bad()


def validate_pipeline(pipeline, model_kind, feature_count, config):
    """Check that fitted state implements the exact versioned training factory."""
    from dataclasses import replace
    from asm_ml.forecasting.training import (
        ModelKind, SupplementalModelKind, TrainingConfig, GradientBoostingConfig,
    )

    if (type(model_kind) not in (ModelKind, SupplementalModelKind)
            or type(config) is not (GradientBoostingConfig if model_kind is SupplementalModelKind.GRADIENT_BOOSTING
                                    else TrainingConfig)):
        raise ContractError("ARTIFACT_MODEL_INCOMPATIBLE", "The artifact requires its exact supported model and training configuration.")
    config = replace(config)
    feature_count = _integer(feature_count, 1, _MAX_FEATURES)
    payload = encode_pipeline(pipeline)
    if payload["kind"] != model_kind.value or payload["feature_count"] != feature_count:
        raise ContractError("ARTIFACT_MODEL_INCOMPATIBLE", "The fitted model identity or feature dimensions do not match its manifest.")
    parameters = payload["model"]["parameters"]
    expected = ({"seed": config.seed, "max_iter": config.logistic_max_iter} if model_kind is ModelKind.LOGISTIC_REGRESSION
                else {"neighbors": config.knn_neighbors} if model_kind is ModelKind.KNN
                else {"seed": config.seed, "max_depth": config.tree_max_depth} if model_kind is ModelKind.DECISION_TREE
                else {"seed": config.seed, "max_depth": config.tree_max_depth, "estimators": config.forest_estimators}
                if model_kind is ModelKind.RANDOM_FOREST
                else {"seed": config.seed, "max_depth": config.max_depth, "estimators": config.n_estimators,
                      "learning_rate": config.learning_rate, "min_samples_leaf": config.min_samples_leaf})
    if parameters != expected:
        raise ContractError("ARTIFACT_MODEL_INCOMPATIBLE", "The fitted parameters do not match the recorded training configuration.")


__all__ = ["encode_pipeline", "decode_pipeline", "validate_pipeline"]
