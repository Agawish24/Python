from flask import Flask, request, jsonify, g
from flask_cors import CORS
import hmac
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
import warnings, time, logging, os as _os
warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%dT%H:%M:%S'
)
logger = logging.getLogger('python-analytics')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MiB request limit
_cors_origins = [o for o in _os.environ.get('CORS_ORIGINS', '').split(',') if o.strip()]
CORS(app, origins=_cors_origins, supports_credentials=True)

_PYTHON_API_KEY = _os.environ.get('PYTHON_SERVICE_API_KEY')
if not _PYTHON_API_KEY:
    logger.warning('PYTHON_SERVICE_API_KEY not set — inter-service auth will be required. Set this env var in production.')

@app.before_request
def start_timer():
    g.start_time = time.time()

@app.after_request
def log_request(response):
    duration_ms = round((time.time() - g.start_time) * 1000, 1)
    level = logging.WARNING if response.status_code >= 400 else logging.INFO
    logger.log(level, '%s %s → %d (%s ms)', request.method, request.path, response.status_code, duration_ms)
    response.headers['X-Duration-Ms'] = str(duration_ms)
    return response

@app.before_request
def verify_internal_key():
    if request.path in ('/health', '/') or request.method == 'OPTIONS':
        return None
    if not _PYTHON_API_KEY:
        return jsonify({'error': 'Service authentication not configured — set PYTHON_SERVICE_API_KEY'}), 503
    incoming = request.headers.get('X-API-Key', '')
    if not hmac.compare_digest(incoming, _PYTHON_API_KEY or ''):
        return jsonify({'error': 'Unauthorized — missing or invalid X-API-Key'}), 401
    return None

def validate_df(df, min_rows=2, required_numeric=0, context='endpoint'):
    """Validate a DataFrame before running ML. Returns (ok, error_str)."""
    if df is None or df.empty:
        return False, f'{context}: no data rows provided'
    if len(df) < min_rows:
        return False, f'{context}: need at least {min_rows} rows, got {len(df)}'
    if required_numeric > 0:
        n_numeric = len(df.select_dtypes(include=[np.number]).columns)
        if n_numeric < required_numeric:
            return False, f'{context}: need at least {required_numeric} numeric column(s), found {n_numeric}'
    return True, None

def stratified_split_indices(y, test_fraction=0.2, random_state=42):
    """Create deterministic train/test indices with every class in both sets."""
    labels = np.asarray(y)
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2 or counts.min() < 2:
        raise ValueError('Each class needs at least two samples for a stratified split')
    rng = np.random.RandomState(random_state)
    train_indices, test_indices = [], []
    for class_label in classes:
        indices = np.flatnonzero(labels == class_label)
        rng.shuffle(indices)
        test_count = max(1, int(np.ceil(len(indices) * test_fraction)))
        test_count = min(test_count, len(indices) - 1)
        test_indices.extend(indices[:test_count].tolist())
        train_indices.extend(indices[test_count:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return np.asarray(train_indices, dtype=int), np.asarray(test_indices, dtype=int)

def df_from_rows(rows):
    df = pd.DataFrame(rows)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass
    return df

@app.route('/health')
def health():
    ready = _PYTHON_API_KEY is not None
    return jsonify({
        'status': 'ok' if ready else 'not_ready',
        'service': 'python-analytics',
        'auth_configured': ready
    }), 200 if ready else 503

@app.route('/analytics/regression', methods=['POST'])
def regression():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('data', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        df = df_from_rows(rows)
        ok, err = validate_df(df, min_rows=10, required_numeric=1, context='regression')
        if not ok:
            return jsonify({'error': err}), 400
        target = body.get('target')
        if target is not None and not isinstance(target, str):
            return jsonify({'error': 'target must be a column name'}), 400
        features = body.get('features', [])
        if not isinstance(features, list) or any(not isinstance(col, str) for col in features):
            return jsonify({'error': 'features must be an array of column names'}), 400
        if len(set(features)) != len(features):
            return jsonify({'error': 'features must not contain duplicates'}), 400
        model_type = body.get('model', 'linear')
        if model_type not in ('linear', 'random_forest'):
            return jsonify({'error': 'model must be linear or random_forest'}), 400

        # Auto-select first numeric column when target not provided
        if not target:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            target = num_cols[0] if num_cols else None
        if not target or target not in df.columns:
            return jsonify({'error': f'Target column "{target}" not found — provide target in request body'}), 400

        if not features:
            features = [c for c in df.select_dtypes(include=[np.number]).columns if c != target]
        else:
            invalid_features = [col for col in features if col not in df.columns or col == target]
            if invalid_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {invalid_features}'}), 400

        non_numeric_features = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric_features:
            return jsonify({'error': f'Regression currently requires numeric feature columns: {non_numeric_features}'}), 400

        # Coerce target explicitly and exclude missing or infinite values before fitting.
        df_model = df[features].copy()
        for col in features:
            df_model[col] = pd.to_numeric(df_model[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        target_values = pd.to_numeric(df[target], errors='coerce').replace([np.inf, -np.inf], np.nan)
        df_model[target] = target_values
        df_clean = df_model.dropna()
        if len(df_clean) < 10:
            return jsonify({'error': f'Regression requires at least 10 complete finite rows after cleaning; found {len(df_clean)}'}), 400
        if not features:
            return jsonify({'error': 'At least one numeric feature column is required'}), 400
        X = df_clean[features]
        y = df_clean[target]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        if model_type == 'random_forest':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model = LinearRegression()

        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)

        result = {
            'model': model_type,
            'features': features,
            'target': target,
            'metrics': {
                'r2_score': round(r2_score(y_test, y_pred), 4),
                'rmse': round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
                'mse': round(float(mean_squared_error(y_test, y_pred)), 4)
            },
            'sample_size': len(df_clean),
            'train_size': len(X_train),
            'test_size': len(X_test),
            'predictions': [{'actual': float(a), 'predicted': float(p)} for a, p in zip(y_test.values[:50], y_pred[:50])],
            'prediction_indices': y_test.index.tolist()[:50]
        }

        if model_type == 'linear' and hasattr(model, 'coef_'):
            result['coefficients'] = dict(zip(features, [round(float(c), 4) for c in model.coef_]))
            result['intercept'] = round(float(model.intercept_), 4)
        elif hasattr(model, 'feature_importances_'):
            result['feature_importance'] = dict(zip(features, [round(float(c), 4) for c in model.feature_importances_]))

        return jsonify(result)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analytics/clustering', methods=['POST'])
def clustering():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('data', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        df = df_from_rows(rows)
        ok, err = validate_df(df, min_rows=5, required_numeric=1, context='clustering')
        if not ok:
            return jsonify({'error': err}), 400
        features = body.get('features', [])
        algorithm = body.get('algorithm', 'kmeans')
        if algorithm not in ('kmeans', 'dbscan'):
            return jsonify({'error': 'algorithm must be either "kmeans" or "dbscan"'}), 400
        if not features:
            features = list(df.select_dtypes(include=[np.number]).columns)
        if not isinstance(features, list) or not features or any(not isinstance(c, str) for c in features):
            return jsonify({'error': 'features must be a non-empty list of column names'}), 400
        if len(set(features)) != len(features):
            return jsonify({'error': 'features must not contain duplicate columns'}), 400
        missing_features = [c for c in features if c not in df.columns]
        if missing_features:
            return jsonify({'error': f'Unknown feature columns: {missing_features}'}), 400
        non_numeric_features = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric_features:
            return jsonify({'error': f'Clustering requires numeric feature columns: {non_numeric_features}'}), 400

        df_clean = df[features].replace([np.inf, -np.inf], np.nan).dropna()
        if len(df_clean) < 2:
            return jsonify({'error': 'Clustering requires at least 2 complete finite rows'}), 400
        if algorithm == 'dbscan' and len(df_clean) > 5000:
            return jsonify({'error': 'DBSCAN is limited to 5000 complete rows to protect service memory; sample the dataset or use KMeans'}), 400
        scaler = StandardScaler()
        X = scaler.fit_transform(df_clean)

        if algorithm == 'dbscan':
            try:
                raw_eps = body.get('eps', 0.5)
                raw_min_samples = body.get('min_samples', 5)
                if isinstance(raw_eps, bool) or isinstance(raw_min_samples, bool) or not (isinstance(raw_min_samples, int) or (isinstance(raw_min_samples, str) and raw_min_samples.strip().isdigit())):
                    return jsonify({'error': 'DBSCAN eps must be numeric and min_samples must be an integer'}), 400
                eps = float(raw_eps)
                min_samples = int(raw_min_samples)
            except (TypeError, ValueError):
                return jsonify({'error': 'DBSCAN eps must be numeric and min_samples must be an integer'}), 400
            if not np.isfinite(eps) or eps <= 0 or min_samples < 1:
                return jsonify({'error': 'DBSCAN eps must be finite and greater than 0; min_samples must be at least 1'}), 400
            model = DBSCAN(eps=eps, min_samples=min_samples)
        else:
            try:
                raw_clusters = body.get('n_clusters', 3)
                if isinstance(raw_clusters, bool) or not (isinstance(raw_clusters, int) or (isinstance(raw_clusters, str) and raw_clusters.strip().isdigit())):
                    raise ValueError('n_clusters must be an integer')
                n_clusters = int(raw_clusters)
            except (TypeError, ValueError):
                return jsonify({'error': 'n_clusters must be an integer'}), 400
            if n_clusters < 2 or n_clusters > len(df_clean):
                return jsonify({'error': f'n_clusters must be between 2 and the {len(df_clean)} usable rows'}), 400
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

        labels = model.fit_predict(X)
        df_clean = df_clean.copy()
        df_clean['cluster'] = labels

        cluster_stats = df_clean.groupby('cluster').agg(['mean', 'std', 'count']).round(4)
        unique_labels, counts = np.unique(labels, return_counts=True)

        return jsonify({
            'algorithm': algorithm,
            'features': features,
            'n_clusters': int(len(unique_labels)),
            'cluster_sizes': dict(zip([int(l) for l in unique_labels], [int(c) for c in counts])),
            'cluster_centers': df_clean.groupby('cluster')[features].mean().round(4).to_dict(),
            'sample_points': df_clean.head(200).to_dict(orient='records'),
            'sample_indices': df_clean.head(200).index.tolist(),
            'inertia': float(model.inertia_) if hasattr(model, 'inertia_') else None
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analytics/classification', methods=['POST'])
def classification():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('data', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        df = df_from_rows(rows)
        ok, err = validate_df(df, min_rows=10, context='classification')
        if not ok:
            return jsonify({'error': err}), 400

        target = body.get('target')
        if not isinstance(target, str) or not target:
            return jsonify({'error': 'target must be a column name'}), 400
        features = body.get('features', [])
        if not isinstance(features, list) or any(not isinstance(col, str) for col in features):
            return jsonify({'error': 'features must be an array of column names'}), 400
        if len(set(features)) != len(features):
            return jsonify({'error': 'features must not contain duplicates'}), 400
        model_type = body.get('model', 'random_forest')
        if model_type not in ('logistic', 'random_forest'):
            return jsonify({'error': 'model must be logistic or random_forest'}), 400

        if not target or target not in df.columns:
            return jsonify({'error': f'Target column "{target}" not found'}), 400

        if not features:
            features = [c for c in df.columns if c != target]
        else:
            invalid_features = [col for col in features if col not in df.columns or col == target]
            if invalid_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {invalid_features}'}), 400
        if not features:
            return jsonify({'error': 'No valid feature columns after excluding target'}), 400

        # Missing predictor values are imputed; only rows without a target are removed.
        df_clean = df[features + [target]].dropna(subset=[target])
        if len(df_clean) < 10:
            return jsonify({'error': 'Classification requires at least 10 rows with a target value'}), 400

        le = LabelEncoder()
        y = le.fit_transform(df_clean[target].astype(str))
        class_counts = pd.Series(y).value_counts()
        n_classes = len(class_counts)
        if n_classes < 2:
            return jsonify({'error': 'Classification requires at least two target classes'}), 400
        if int(class_counts.min()) < 2:
            return jsonify({'error': 'Each target class needs at least two rows for a stratified split'}), 400

        X = df_clean[features].copy().replace([np.inf, -np.inf], np.nan)
        features = [col for col in features if X[col].notna().any()]
        if not features:
            return jsonify({'error': 'Selected feature columns contain no usable observations'}), 400
        X = X[features].copy()
        numeric_cols = [c for c in features if pd.api.types.is_numeric_dtype(X[c])]
        categorical_cols = [c for c in features if c not in numeric_cols]
        for col in categorical_cols:
            X[col] = X[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        transformers = []
        if numeric_cols:
            numeric_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            transformers.append(('num', numeric_pipeline, numeric_cols))
        if categorical_cols:
            categorical_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=50))
            ])
            transformers.append(('cat', categorical_pipeline, categorical_cols))
        preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

        # Allocate samples within each class so rare classes appear in both sets.
        try:
            train_indices, test_indices = stratified_split_indices(y, test_fraction=0.2, random_state=42)
        except ValueError as split_error:
            return jsonify({'error': str(split_error)}), 400
        X_train, X_test = X.iloc[train_indices], X.iloc[test_indices]
        y_train, y_test = y[train_indices], y[test_indices]

        if model_type == 'logistic':
            model = LogisticRegression(random_state=42, max_iter=1000)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)

        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        result = {
            'model': model_type,
            'features': features,
            'target': target,
            'classes': list(le.classes_),
            'accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
            'sample_size': len(df_clean),
            'train_size': len(X_train),
            'test_size': len(X_test),
        }
        if hasattr(model, 'feature_importances_'):
            transformed_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
            result['feature_importance'] = dict(zip(
                [str(name) for name in transformed_names],
                [round(float(value), 4) for value in model.feature_importances_]
            ))

        return jsonify(result)
    except Exception:
        logger.exception('classification error')
        return jsonify({'error': 'Classification failed; check the input data and service logs'}), 500

@app.route('/analytics/forecast', methods=['POST'])
def forecast():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('data', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        df = df_from_rows(rows)
        ok, err = validate_df(df, min_rows=4, context='forecast')
        if not ok:
            return jsonify({'error': err}), 400
        value_col = body.get('value_column')
        date_col = body.get('date_column')
        raw_periods = body.get('periods', 10)
        if isinstance(raw_periods, bool) or not (isinstance(raw_periods, int) or (isinstance(raw_periods, str) and raw_periods.strip().isdigit())):
            return jsonify({'error': 'periods must be an integer between 1 and 365'}), 400
        periods = int(raw_periods)
        method = body.get('method', 'exponential')
        if periods < 1 or periods > 365:
            return jsonify({'error': 'periods must be between 1 and 365'}), 400
        if method not in ('exponential', 'arima'):
            return jsonify({'error': 'method must be either "exponential" or "arima"'}), 400

        if not value_col or value_col not in df.columns:
            return jsonify({'error': f'Value column "{value_col}" not found'}), 400
        if date_col is not None and date_col not in df.columns:
            return jsonify({'error': f'Date column "{date_col}" not found'}), 400

        # Sort by date column if provided, otherwise use input order
        if date_col:
            df_sorted = df.copy()
            df_sorted['_date_parsed'] = pd.to_datetime(df_sorted[date_col], errors='coerce')
            df_sorted['_val_parsed'] = pd.to_numeric(df_sorted[value_col], errors='coerce')
            # Drop rows where EITHER date or value is missing — keep them paired
            df_sorted = df_sorted.dropna(subset=['_date_parsed', '_val_parsed'])
            df_sorted = df_sorted.sort_values('_date_parsed')
            df_sorted = df_sorted.replace([np.inf, -np.inf], np.nan).dropna(subset=['_date_parsed', '_val_parsed'])
            df_sorted = df_sorted.sort_values('_date_parsed')
            series = df_sorted['_val_parsed'].reset_index(drop=True)
            date_index = df_sorted['_date_parsed'].reset_index(drop=True)
        else:
            numeric_values = pd.to_numeric(df[value_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            series = numeric_values.dropna().reset_index(drop=True)
            date_index = None
        if len(series) < 4:
            return jsonify({'error': 'Need at least 4 data points for forecasting'}), 400

        if method == 'arima':
            model = ARIMA(series, order=(1,1,1))
            fitted = model.fit()
            forecast_vals = fitted.forecast(steps=periods)
            conf_int = fitted.get_forecast(steps=periods).conf_int()
        else:
            model = ExponentialSmoothing(series, trend='add', seasonal=None)
            fitted = model.fit()
            forecast_vals = fitted.forecast(periods)
            conf_int = None

        history_values = series.values[-50:]
        history_dates = date_index.iloc[-50:].tolist() if date_index is not None else [None] * len(history_values)
        history_start = len(series) - len(history_values)
        historical = [
            {'index': int(history_start + i), 'value': float(value),
             'date': str(history_dates[i]) if history_dates[i] is not None else None}
            for i, value in enumerate(history_values)
        ]
        forecast_list = [{'index': int(len(series) + i), 'value': round(float(v), 4)} for i, v in enumerate(forecast_vals)]

        return jsonify({
            'method': method,
            'value_column': value_col,
            'date_column': date_col,
            'historical': historical,
            'forecast': forecast_list,
            'periods': periods
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analytics/outliers', methods=['POST'])
def outliers():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('data', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        df = df_from_rows(rows)
        ok, err = validate_df(df, min_rows=5, required_numeric=1, context='outlier_detection')
        if not ok:
            return jsonify({'error': err}), 400
        features = body.get('features', [])
        if not features:
            features = list(df.select_dtypes(include=[np.number]).columns)
        if not isinstance(features, list) or not features or any(not isinstance(c, str) for c in features):
            return jsonify({'error': 'features must be a non-empty list of column names'}), 400
        if len(set(features)) != len(features):
            return jsonify({'error': 'features must not contain duplicate columns'}), 400
        missing_features = [c for c in features if c not in df.columns]
        if missing_features:
            return jsonify({'error': f'Unknown feature columns: {missing_features}'}), 400
        non_numeric_features = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric_features:
            return jsonify({'error': f'Outlier detection requires numeric feature columns: {non_numeric_features}'}), 400

        df_clean = df[features].replace([np.inf, -np.inf], np.nan).dropna()
        if len(df_clean) < 5:
            return jsonify({'error': 'Outlier detection requires at least 5 complete finite rows'}), 400
        scaler = StandardScaler()
        X = scaler.fit_transform(df_clean)

        model = IsolationForest(contamination=0.1, random_state=42)
        preds = model.fit_predict(X)
        scores = model.decision_function(X)

        df_result = df_clean.copy()
        df_result['is_outlier'] = (preds == -1)
        df_result['anomaly_score'] = scores.round(4)

        outlier_indices = df_result[df_result['is_outlier']].index.tolist()

        return jsonify({
            'total_points': len(df_clean),
            'outliers_found': int((preds == -1).sum()),
            'outlier_percentage': round(float((preds == -1).mean() * 100), 2),
            'outlier_indices': outlier_indices[:100],
            'sample_indices': df_result.head(200).index.tolist(),
            'sample': df_result.head(200).to_dict(orient='records')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/monte-carlo', methods=['POST'])
def monte_carlo():
    """
    Enterprise Monte Carlo simulation.
    Supports: normal, uniform, triangular, lognormal distributions.
    Returns: composite histogram, per-variable tornado sensitivity, confidence bands,
             baseline comparison, and distribution preview curves.
    """
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        variables = data.get('variables', [])
        if not isinstance(variables, list) or not variables or len(variables) > 100:
            return jsonify({'error': 'variables must be a non-empty list containing at most 100 variables'}), 400
        raw_iterations = data.get('iterations', 10000)
        if isinstance(raw_iterations, bool) or not (isinstance(raw_iterations, int) or (isinstance(raw_iterations, str) and raw_iterations.strip().isdigit())):
            return jsonify({'error': 'iterations must be an integer between 100 and 100000'}), 400
        iterations = int(raw_iterations)
        if iterations < 100 or iterations > 100000:
            return jsonify({'error': 'iterations must be between 100 and 100000'}), 400
        if iterations * len(variables) > 5000000:
            return jsonify({'error': 'Simulation exceeds the 5,000,000 variable-sample limit; reduce iterations or variables'}), 400
        baseline_raw = data.get('baseline_value', None)
        baseline_provided = baseline_raw is not None
        try:
            if isinstance(baseline_raw, bool):
                raise ValueError('boolean baseline is invalid')
            baseline_value = float(baseline_raw) if baseline_provided else 0.0
        except (TypeError, ValueError):
            return jsonify({'error': 'baseline_value must be numeric'}), 400
        if not np.isfinite(baseline_value):
            return jsonify({'error': 'baseline_value must be finite'}), 400

        rng = np.random.default_rng(42)
        PERCENTILES = [1, 5, 10, 25, 50, 75, 90, 95, 99]

        # ── Validate variable names are unique ────────────────────────────
        if any(not isinstance(var, dict) for var in variables):
            return jsonify({'error': 'Each variable must be an object'}), 400
        var_names = [var.get('name', f'var_{i}') for i, var in enumerate(variables)]
        if any(not isinstance(name, str) or not name.strip() for name in var_names):
            return jsonify({'error': 'Each variable must have a non-empty name'}), 400
        if len(var_names) != len(set(var_names)):
            return jsonify({'error': 'Duplicate variable names detected — each variable must have a unique name'}), 400

        # ── Sample each variable across all iterations ────────────────────
        var_samples = {}  # name → array of N samples
        for i, var in enumerate(variables):
            name = var_names[i]
            dist = var.get('distribution', 'normal')
            if dist not in ('normal', 'uniform', 'triangular', 'lognormal'):
                return jsonify({'error': f'Unsupported distribution for {name}: {dist}'}), 400
            try:
                base = float(var.get('baseValue', 1))
                unc = float(var.get('uncertainty', 0.1))
                weight = float(var.get('weight', 1))
                default_lo, default_hi = sorted([base * (1 - unc), base * (1 + unc)])
                lo = float(var.get('min', default_lo))
                hi = float(var.get('max', default_hi))
                sigma_ln = float(var.get('sigma', 0.3))
            except (TypeError, ValueError):
                return jsonify({'error': f'Variable {name} contains a non-numeric parameter'}), 400
            numeric_params = [base, unc, weight, lo, hi, sigma_ln]
            if not all(np.isfinite(value) for value in numeric_params):
                return jsonify({'error': f'Variable {name} parameters must all be finite'}), 400
            if unc < 0 or lo > hi or (dist == 'triangular' and not lo <= base <= hi):
                return jsonify({'error': f'Variable {name} has invalid uncertainty or min/base/max bounds'}), 400
            if dist == 'lognormal' and sigma_ln <= 0:
                return jsonify({'error': f'Variable {name} sigma must be greater than 0'}), 400

            if dist == 'normal':
                sigma = abs(base) * unc if unc <= 1 else unc
                samples = rng.normal(base, max(sigma, 1e-9), iterations)
            elif dist == 'uniform':
                samples = rng.uniform(lo, hi, iterations)
            elif dist == 'triangular':
                samples = rng.triangular(lo, base, hi, iterations)
            elif dist == 'lognormal':
                mu_ln = np.log(max(abs(base), 1e-9))
                samples = rng.lognormal(mu_ln, sigma_ln, iterations)
                if base < 0:
                    samples = -samples  # preserve sign for negative base
            else:
                samples = np.full(iterations, base)

            if not np.isfinite(samples).all():
                return jsonify({'error': f'Variable {name} produced non-finite samples; reduce its parameters'}), 400
            var_samples[name] = samples

        # ── Composite result = weighted sum across variables ──────────────
        composite = np.zeros(iterations)
        for i, var in enumerate(variables):
            name   = var_names[i]
            weight = float(var.get('weight', 1))
            if name in var_samples:
                composite += var_samples[name] * weight

        composite_arr = composite
        if not np.isfinite(composite_arr).all():
            return jsonify({'error': 'Composite simulation produced non-finite values; reduce variable magnitudes or weights'}), 400

        # ── Histogram (50 bins) ───────────────────────────────────────────
        hist_counts, hist_edges = np.histogram(composite_arr, bins=50)

        # ── Per-variable tornado sensitivity ──────────────────────────────
        # Hold all variables at their base value; perturb one at a time using data-driven range
        tornado = []
        base_composite = sum(
            float(v.get('baseValue', 1)) * float(v.get('weight', 1))
            for v in variables
        )
        for i, var in enumerate(variables):
            name   = var_names[i]
            base   = float(var.get('baseValue', 1))
            unc    = float(var.get('uncertainty', 0.1))
            weight = float(var.get('weight', 1))

            # Tornado: one-at-a-time sensitivity using actual sample deviations
            # low/high candidates = B + (P5 - base) * w, B + (P95 - base) * w
            # Then sort to ensure low <= high (handles negative weights correctly)
            s = var_samples[name]
            p5, p95 = float(np.percentile(s, 5)), float(np.percentile(s, 95))
            low_candidate  = base_composite + (p5 - base) * weight
            high_candidate = base_composite + (p95 - base) * weight
            low_val, high_val = sorted([low_candidate, high_candidate])

            tornado.append({
                'name':       name,
                'low':        round(float(low_val), 4),
                'high':       round(float(high_val), 4),
                'base':       round(float(base_composite), 4),
                'swing':      round(float(high_val - low_val), 4),
                'swing_pct':  round(float((high_val - low_val) / max(abs(base_composite), 1e-9) * 100), 2),
                'distribution': var.get('distribution', 'normal'),
            })

        tornado.sort(key=lambda x: abs(x['swing']), reverse=True)

        # ── Per-variable distribution preview (curve points) ──────────────
        dist_previews = {}
        for var in variables:
            name = var.get('name', '')
            if name not in var_samples:
                continue
            s = var_samples[name]
            mini, maxi = float(np.min(s)), float(np.max(s))
            x_pts = np.linspace(mini, maxi, 40).tolist()
            h, e  = np.histogram(s, bins=40)
            h_norm = (h / max(h.max(), 1)).tolist()
            dist_previews[name] = {'x': [round(v, 4) for v in x_pts], 'y': [round(v, 4) for v in h_norm]}

        # ── Percentile bands ──────────────────────────────────────────────
        # These are percentile ranges of simulated outcomes, NOT confidence intervals for a parameter
        pct_values = {str(p): round(float(np.percentile(composite_arr, p)), 4) for p in PERCENTILES}
        # prob_above_baseline: only meaningful when baseline was explicitly provided
        prob_above_baseline = float(np.mean(composite_arr > baseline_value)) if baseline_provided else None

        return jsonify({
            'iterations':           iterations,
            'mean':                 round(float(np.mean(composite_arr)), 4),
            'std':                  round(float(np.std(composite_arr)), 4),
            'min':                  round(float(np.min(composite_arr)), 4),
            'max':                  round(float(np.max(composite_arr)), 4),
            'percentiles':          pct_values,
            'histogram':            {'counts': hist_counts.tolist(), 'edges': [round(float(e), 4) for e in hist_edges]},
            'tornado':              tornado,
            'dist_previews':        dist_previews,
            'prob_above_baseline':  prob_above_baseline,
            'percentile_band_90':   [pct_values.get('5'),  pct_values.get('95')],
            'percentile_band_50':   [pct_values.get('25'), pct_values.get('75')],
            'samples':              [round(float(x), 4) for x in composite_arr[:200]],
        })
    except Exception as e:
        logger.exception('monte-carlo error')
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/prophet-forecast', methods=['POST'])
def prophet_forecast():
    try:
        from prophet import Prophet
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = data.get('rows', [])
        date_col = data.get('date_col')
        value_col = data.get('value_col')
        raw_periods = data.get('periods', 30)
        if isinstance(raw_periods, bool) or not (isinstance(raw_periods, int) or (isinstance(raw_periods, str) and raw_periods.strip().isdigit())):
            return jsonify({'error': 'periods must be an integer between 1 and 3650'}), 400
        periods = int(raw_periods)
        freq = data.get('freq', 'D')

        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows) or not isinstance(date_col, str) or not date_col or not isinstance(value_col, str) or not value_col:
            return jsonify({'error': 'rows, date_col, and value_col are required'}), 400
        if periods < 1 or periods > 3650:
            return jsonify({'error': 'periods must be between 1 and 3650'}), 400
        if not isinstance(freq, str) or not freq.strip():
            return jsonify({'error': 'freq must be a valid pandas frequency string'}), 400

        df = pd.DataFrame(rows)
        missing_columns = [column for column in (date_col, value_col) if column not in df.columns]
        if missing_columns:
            return jsonify({'error': f'Unknown forecast columns: {missing_columns}'}), 400
        df = df[[date_col, value_col]].rename(columns={date_col: 'ds', value_col: 'y'})
        df['ds'] = pd.to_datetime(df['ds'], errors='coerce')
        df['y'] = pd.to_numeric(df['y'], errors='coerce')
        df['y'] = df['y'].replace([np.inf, -np.inf], np.nan)
        df = df.dropna().sort_values('ds').reset_index(drop=True)
        try:
            pd.tseries.frequencies.to_offset(freq)
        except (TypeError, ValueError):
            return jsonify({'error': 'freq must be a valid pandas frequency string'}), 400

        if len(df) < 10:
            return jsonify({'error': 'Need at least 10 data points for forecasting'}), 400

        model = Prophet(daily_seasonality=False, weekly_seasonality=True, yearly_seasonality=True)
        model.fit(df)

        future = model.make_future_dataframe(periods=periods, freq=freq)
        forecast = model.predict(future)

        return jsonify({
            'forecast': forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(periods + len(df)).assign(ds=lambda x: x['ds'].dt.strftime('%Y-%m-%d')).to_dict(orient='records'),
            'historical': df.assign(ds=lambda x: x['ds'].dt.strftime('%Y-%m-%d')).to_dict(orient='records'),
            'components': {
                'trend': forecast[['ds', 'trend']].assign(ds=lambda x: x['ds'].dt.strftime('%Y-%m-%d')).to_dict(orient='records'),
            },
            'periods': periods,
            'model': 'Prophet',
        })
    except ImportError:
        return jsonify({'error': 'Prophet not installed'}), 501
    except Exception as e:
        logger.exception('prophet-forecast error')
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/prescriptive', methods=['POST'])
def prescriptive():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = data.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        target_col = data.get('target_col')
        optimize_for = data.get('optimize_for', 'maximize')
        feature_cols = data.get('feature_cols', [])
        if not isinstance(feature_cols, list) or any(not isinstance(col, str) for col in feature_cols):
            return jsonify({'error': 'feature_cols must be an array of column names'}), 400
        if len(set(feature_cols)) != len(feature_cols):
            return jsonify({'error': 'feature_cols must not contain duplicates'}), 400

        if optimize_for not in ('maximize', 'minimize'):
            return jsonify({'error': 'optimize_for must be either "maximize" or "minimize"'}), 400

        if not rows:
            return jsonify({'error': 'rows required'}), 400

        df = df_from_rows(rows)

        # Auto-select first numeric column when target_col not provided
        if not target_col:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                for c in df.columns:
                    if not pd.to_numeric(df[c], errors='coerce').isna().all():
                        num_cols.append(c)
            target_col = num_cols[0] if num_cols else None
            if not target_col:
                return jsonify({'error': 'No numeric columns found; provide target_col'}), 400

        if target_col not in df.columns:
            return jsonify({'error': f'Column {target_col} not found'}), 400

        # Coerce target to numeric — give a clear error if it's a text column
        df[target_col] = pd.to_numeric(df[target_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        if df[target_col].isna().all():
            return jsonify({
                'error': f'"{target_col}" is a text column and cannot be optimized. '
                         'Please select a numeric column (e.g. revenue, price, count).'
            }), 400

        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]

        # Keep only user-selected columns that actually exist AND are numeric
        if feature_cols:
            unknown_features = [col for col in feature_cols if col not in df.columns or col == target_col]
            if unknown_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {unknown_features}'}), 400
            coerced = []
            for col in feature_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
                if not df[col].isna().all():
                    coerced.append(col)
            feature_cols = coerced
        else:
            feature_cols = numeric_cols[:8]

        if not feature_cols:
            return jsonify({'error': 'No usable numeric feature columns found. '
                                     'Your dataset needs at least one numeric column besides the target.'}), 400

        df_clean = df[feature_cols + [target_col]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(df_clean) < 10:
            return jsonify({'error': 'Insufficient data after cleaning (need ≥ 10 rows with non-null numeric values)'}), 400

        X = df_clean[feature_cols]
        y = df_clean[target_col]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_scaled, y)

        importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)

        # Generate recommendations
        recommendations = []
        best_row = df_clean.loc[df_clean[target_col].idxmax() if optimize_for == 'maximize' else df_clean[target_col].idxmin()]
        current_mean = float(y.mean())
        current_best = float(y.max() if optimize_for == 'maximize' else y.min())

        for feat in importances.head(5).index:
            feat_importance = float(importances[feat])
            best_val = float(best_row[feat])
            current_val = float(df_clean[feat].mean())
            direction = 'increase' if best_val > current_val else 'decrease'
            pct_change = abs(best_val - current_val) / (abs(current_val) + 1e-9) * 100

            recommendations.append({
                'feature': feat,
                'importance': round(feat_importance, 4),
                'action': f'{direction.capitalize()} "{feat}" by ~{pct_change:.1f}%',
                'current_avg': round(current_val, 4),
                'optimal_value': round(best_val, 4),
                'expected_impact': f'Potential {optimize_for} of {target_col}',
            })

        # What-if prediction
        optimal_X = df_clean[feature_cols].copy()
        for feat in importances.head(3).index:
            if optimize_for == 'maximize':
                optimal_X[feat] = df_clean[feat].quantile(0.9)
            else:
                optimal_X[feat] = df_clean[feat].quantile(0.1)

        predicted_optimal = float(model.predict(scaler.transform(optimal_X)).mean())

        return jsonify({
            'target': target_col,
            'optimize_for': optimize_for,
            'current_mean': round(current_mean, 4),
            'current_best': round(current_best, 4),
            'predicted_optimal': round(predicted_optimal, 4),
            'improvement_pct': round(
                (predicted_optimal - current_mean) / (abs(current_mean) + 1e-9) * 100
                if optimize_for == 'maximize'
                else (current_mean - predicted_optimal) / (abs(current_mean) + 1e-9) * 100,
                2
            ),
            'feature_importance': importances.round(4).to_dict(),
            'recommendations': recommendations,
            'model': 'RandomForest',
            'rows_used': len(df_clean),
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/root-cause', methods=['POST'])
def root_cause():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = data.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        target_col = data.get('target_col')
        segment_col = data.get('segment_col')

        if not rows:
            return jsonify({'error': 'rows required'}), 400

        df = df_from_rows(rows)

        # Auto-select first numeric column when target_col not provided
        if not target_col:
            num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not num_cols:
                for c in df.columns:
                    if not pd.to_numeric(df[c], errors='coerce').isna().all():
                        num_cols.append(c)
            target_col = num_cols[0] if num_cols else None
            if not target_col:
                return jsonify({'error': 'No numeric columns found; provide target_col'}), 400

        if target_col not in df.columns:
            return jsonify({'error': f'Column {target_col} not found'}), 400
        if segment_col is not None:
            if not isinstance(segment_col, str) or not segment_col.strip():
                return jsonify({'error': 'segment_col must be a non-empty column name'}), 400
            if segment_col not in df.columns:
                return jsonify({'error': f'Segment column {segment_col} not found'}), 400
            if segment_col == target_col:
                return jsonify({'error': 'segment_col must be different from target_col'}), 400
            segment_count = int(df[segment_col].nunique(dropna=True))
            if segment_count < 2:
                return jsonify({'error': 'segment_col must contain at least two distinct non-null groups'}), 400
            segment_name = segment_col.lower()
            identifier_like = segment_name in ('id', 'uuid', 'guid') or segment_name.endswith(('_id', '_uuid', '_guid', '_key'))
            if identifier_like and segment_count > max(10, int(len(df) * 0.5)):
                return jsonify({'error': 'Identifier-like columns are not valid segmentation dimensions; choose a categorical business attribute'}), 400
            max_segments = min(100, max(20, int(len(df) * 0.5)))
            if segment_count > max_segments:
                return jsonify({'error': f'segment_col has too many distinct values ({segment_count}); use a lower-cardinality categorical column'}), 400

        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        target_values = pd.to_numeric(df[target_col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        y = target_values.dropna()
        if len(y) < 2:
            return jsonify({'error': 'Root-cause analysis requires at least 2 finite target observations'}), 400

        q1, q3 = y.quantile(0.25), y.quantile(0.75)
        iqr = q3 - q1
        outlier_mask = (y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)

        # Correlation analysis
        correlations = {}
        for col in numeric_cols[:10]:
            try:
                corr_df = df[[col, target_col]].apply(pd.to_numeric, errors='coerce').dropna()
                if len(corr_df) > 5:
                    r = float(corr_df.corr().iloc[0, 1])
                    if not np.isnan(r):
                        correlations[col] = round(r, 4)
            except:
                pass

        sorted_corr = dict(sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True))

        # Segment analysis
        segment_analysis = {}
        if segment_col and segment_col in df.columns:
            for seg_val, group in df.groupby(segment_col):
                seg_target = pd.to_numeric(group[target_col], errors='coerce').dropna()
                if len(seg_target) > 0:
                    segment_analysis[str(seg_val)] = {
                        'mean': round(float(seg_target.mean()), 4),
                        'count': len(seg_target),
                        'pct_of_total': round(len(seg_target) / len(df) * 100, 1),
                    }

        return jsonify({
            'target': target_col,
            'overall_mean': round(float(y.mean()), 4),
            'overall_std': round(float(y.std()), 4),
            'outlier_count': int(outlier_mask.sum()),
            'outlier_pct': round(float(outlier_mask.mean() * 100), 2),
            'top_correlations': sorted_corr,
            'segment_analysis': segment_analysis,
            'distribution': {
                'q1': round(float(q1), 4),
                'median': round(float(y.median()), 4),
                'q3': round(float(q3), 4),
                'skewness': round(float(y.skew()), 4),
                'kurtosis': round(float(y.kurt()), 4),
            },
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/automl', methods=['POST'])
def automl():
    """
    Enterprise AutoML: trains 8 models (Random Forest, Gradient Boosting,
    XGBoost, Neural Network/MLP, Logistic/Ridge/Lasso/SVM), selects the winner
    by cross-validated score, and returns per-model metrics + feature importance.
    """
    try:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.linear_model import LogisticRegression, Ridge, Lasso
        from sklearn.svm import SVC, SVR
        from sklearn.neural_network import MLPClassifier, MLPRegressor
        from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        data = body.get('data', [])
        if not isinstance(data, list) or not data or any(not isinstance(row, dict) for row in data):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        target_col = body.get('target_col')
        if not isinstance(target_col, str) or not target_col:
            return jsonify({'error': 'target_col must be a column name'}), 400
        feature_cols = body.get('feature_cols', [])
        if not isinstance(feature_cols, list) or any(not isinstance(col, str) for col in feature_cols):
            return jsonify({'error': 'feature_cols must be an array of column names'}), 400
        if len(set(feature_cols)) != len(feature_cols):
            return jsonify({'error': 'feature_cols must not contain duplicates'}), 400
        task_type = body.get('task_type', 'classification')
        try:
            max_workers = int(body.get('max_workers', 1))
        except (TypeError, ValueError):
            return jsonify({'error': 'max_workers must be an integer between 1 and 4'}), 400
        if max_workers < 1 or max_workers > 4:
            return jsonify({'error': 'max_workers must be between 1 and 4'}), 400
        if task_type not in ('classification', 'regression'):
            return jsonify({'error': 'task_type must be either "classification" or "regression"'}), 400

        df = df_from_rows(data)
        if target_col not in df.columns:
            return jsonify({'error': f'Target column "{target_col}" not found'}), 400

        # Never include target as a feature
        all_feature_cols = [c for c in df.columns if c != target_col]
        if not feature_cols:
            feature_cols = all_feature_cols
        else:
            unknown_features = [col for col in feature_cols if col not in all_feature_cols]
            if unknown_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {unknown_features}'}), 400

        if not feature_cols:
            return jsonify({'error': 'No valid feature columns provided'}), 400

        # Drop rows with missing targets, but keep missing predictors for the
        # fold-local imputers below. Dropping all nulls here bypassed imputation.
        df_clean = df[feature_cols + [target_col]].replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.loc[df_clean[target_col].notna()].copy()
        if len(df_clean) < 20:
            return jsonify({'error': 'Need at least 20 rows for AutoML'}), 400

        X = df_clean[feature_cols].copy()
        y = df_clean[target_col].copy()

        # Identify column types for preprocessing
        numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df_clean[c])]
        categorical_cols = [c for c in feature_cols if c not in numeric_cols]

        # Build preprocessing pipeline (fit inside each CV fold — no leakage)
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=50))
        ])
        preprocessor = ColumnTransformer(transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ], remainder='drop')

        # Encode target for classification
        if task_type == 'classification':
            y_enc = LabelEncoder().fit_transform(y.astype(str))
            # Check for rare classes that would break CV
            class_counts = pd.Series(y_enc).value_counts()
            min_class_count = class_counts.min()
            cv_folds = max(2, min(5, len(df_clean) // 10))
            if min_class_count < 2:
                return jsonify({'error': 'Classification requires at least 2 samples per class for cross-validation'}), 400
            if min_class_count < cv_folds:
                cv_folds = max(2, min_class_count)
            scoring = 'accuracy'
        else:
            y_numeric = pd.to_numeric(y, errors='coerce').replace([np.inf, -np.inf], np.nan)
            valid_target = y_numeric.notna()
            if not valid_target.all():
                df_clean = df_clean.loc[valid_target].copy()
                X = X.loc[valid_target].copy()
                y_numeric = y_numeric.loc[valid_target]
            if len(y_numeric) < 20:
                return jsonify({'error': 'Regression AutoML requires at least 20 finite numeric target observations'}), 400
            y_enc = y_numeric.to_numpy(dtype=float)
            cv_folds = max(2, min(5, len(df_clean) // 10))
            scoring = 'r2'

        # Define models wrapped in pipelines (preprocessing inside CV)
        if task_type == 'classification':
            base_models = {
                'Random Forest': RandomForestClassifier(n_estimators=60, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=60, random_state=42),
                'Logistic Regression': LogisticRegression(max_iter=500, random_state=42),
                'Neural Network': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42),
                'SVM': SVC(kernel='rbf', random_state=42),
            }
        else:
            base_models = {
                'Random Forest': RandomForestRegressor(n_estimators=60, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(n_estimators=60, random_state=42),
                'Ridge Regression': Ridge(),
                'Lasso Regression': Lasso(),
                'Neural Network': MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42),
            }

        # Try XGBoost (optional)
        try:
            import xgboost as xgb
            if task_type == 'classification':
                base_models['XGBoost'] = xgb.XGBClassifier(n_estimators=50, max_depth=4, random_state=42, eval_metric='logloss', verbosity=0, n_jobs=1)
            else:
                base_models['XGBoost'] = xgb.XGBRegressor(n_estimators=50, max_depth=4, random_state=42, verbosity=0, n_jobs=1)
        except ImportError:
            pass

        # Use reproducible shuffled folds so row ordering (e.g. grouped
        # classes or chronological uploads) does not distort validation scores.
        if task_type == 'classification':
            cv_splitter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        else:
            cv_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

        all_scores = {}
        model_details = {}
        best_model_name = None
        best_score = -999

        for name, model in base_models.items():
            # Wrap in pipeline: preprocess inside each CV fold
            pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
            try:
                cv_scores = cross_val_score(pipe, X, y_enc, cv=cv_splitter, scoring=scoring, n_jobs=max_workers)
                mean_score = float(np.mean(cv_scores))
                std_score = float(np.std(cv_scores))
                all_scores[name] = round(mean_score, 4)
                model_details[name] = {
                    'mean': round(mean_score, 4),
                    'std': round(std_score, 4),
                    'cv_scores': [round(float(s), 4) for s in cv_scores],
                    'cv_folds': cv_folds,
                }
                if mean_score > best_score:
                    best_score = mean_score
                    best_model_name = name
            except Exception as model_err:
                all_scores[name] = None
                model_details[name] = {'error': str(model_err)}

        if best_model_name is None:
            return jsonify({
                'error': 'All candidate models failed during cross-validation. Check feature types, missing values, and target distribution.',
                'all_scores': all_scores,
                'model_details': model_details,
                'task_type': task_type,
                'sample_size': len(df_clean),
            }), 422

        # Fit winner on full data for feature importance
        feature_importance = {}
        if best_model_name:
            best_pipe = Pipeline(steps=[('preprocessor', clone(preprocessor)), ('model', clone(base_models[best_model_name]))])
            try:
                best_pipe.fit(X, y_enc)
                model_step = best_pipe.named_steps['model']
                # Get transformed feature names from preprocessor
                try:
                    transformed_features = best_pipe.named_steps['preprocessor'].get_feature_names_out()
                except Exception:
                    transformed_features = feature_cols
                if hasattr(model_step, 'feature_importances_'):
                    fi = model_step.feature_importances_
                    total = fi.sum() or 1
                    # Zip transformed feature names with importances (handles one-hot expansion)
                    feature_importance = {col: round(float(imp / total), 4) for col, imp in zip(transformed_features, fi)}
                elif hasattr(model_step, 'coef_'):
                    coef = np.mean(np.abs(model_step.coef_), axis=0) if model_step.coef_.ndim > 1 else np.abs(model_step.coef_)
                    total = coef.sum() or 1
                    feature_importance = {col: round(float(imp / total), 4) for col, imp in zip(transformed_features, coef)}
            except Exception:
                pass

        # Runner-up gap
        ranked = sorted([(n, s) for n, s in all_scores.items() if s is not None], key=lambda x: x[1], reverse=True)
        winner_gap = None
        if len(ranked) >= 2:
            winner_gap = round(float(ranked[0][1] - ranked[1][1]), 4)

        return jsonify({
            'task_type': task_type,
            'best_model': best_model_name,
            'best_score': round(best_score, 4),
            'metric': scoring,
            'all_scores': all_scores,
            'model_details': model_details,
            'feature_importance': feature_importance,
            'sample_size': len(df_clean),
            'features_used': feature_cols,
            'cv_folds': cv_folds,
            'winner_gap': winner_gap,
            'models_compared': len(base_models),
            'recommendation': f'Best: {best_model_name} ({scoring}={round(best_score, 3)}). {"Accuracy ≥0.8 is strong." if scoring=="accuracy" else "R² ≥0.7 is strong."}'
        })
    except Exception as e:
        logger.exception('automl error')
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/anomaly-stream', methods=['POST'])
def anomaly_stream():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        data = body.get('data', [])
        try:
            threshold = float(body.get('threshold', 2.5))
            window = int(body.get('window', 10))
        except (TypeError, ValueError):
            return jsonify({'error': 'threshold must be numeric and window must be an integer'}), 400

        if not data:
            return jsonify({'error': 'data array required'}), 400
        if not np.isfinite(threshold) or threshold <= 0:
            return jsonify({'error': 'threshold must be finite and greater than 0'}), 400
        if window < 2:
            return jsonify({'error': 'window must be at least 2'}), 400

        try:
            series = np.asarray(data, dtype=float)
        except (TypeError, ValueError):
            return jsonify({'error': 'data must contain only numeric observations'}), 400
        if series.ndim != 1 or len(series) < 2 or not np.isfinite(series).all():
            return jsonify({'error': 'data must contain at least 2 finite numeric observations'}), 400
        anomalies = []
        scores = []

        for i in range(len(series)):
            # Use previous window only (exclude current observation from baseline)
            start = max(0, i - window)
            window_data = series[start:i]  # Exclude current observation
            min_baseline = min(3, window)
            if len(window_data) < min_baseline:
                scores.append(0.0)
                continue
            mean = float(np.mean(window_data))
            std = float(np.std(window_data)) if len(window_data) > 1 else 0.0
            z = abs(series[i] - mean) / (std + 1e-9)
            scores.append(round(float(z), 4))
            if z > threshold:
                anomalies.append({
                    'index': i,
                    'value': float(series[i]),
                    'z_score': round(float(z), 4),
                    'window_mean': round(mean, 4),
                    'window_std': round(std, 4),
                })

        return jsonify({
            'total_points': len(series),
            'anomalies_found': len(anomalies),
            'anomaly_rate': round(len(anomalies) / max(len(series), 1) * 100, 2),
            'anomalies': anomalies[:100],
            'scores': scores[:500],
            'threshold': threshold,
            'window': window,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/geo-cluster', methods=['POST'])
def geo_cluster():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        points = body.get('points', [])
        algorithm = body.get('algorithm', 'kmeans')

        if not isinstance(points, list) or len(points) < 2 or any(not isinstance(point, dict) for point in points):
            return jsonify({'error': 'points must contain at least 2 coordinate objects'}), 400
        if algorithm not in ('kmeans', 'dbscan'):
            return jsonify({'error': 'algorithm must be either "kmeans" or "dbscan"'}), 400
        try:
            coords = np.asarray([[p['lat'], p['lng']] for p in points], dtype=float)
        except (KeyError, TypeError, ValueError, IndexError):
            return jsonify({'error': 'Each point must contain numeric lat and lng values'}), 400
        if coords.shape != (len(points), 2) or not np.isfinite(coords).all():
            return jsonify({'error': 'Coordinates must be finite latitude/longitude pairs'}), 400
        if ((coords[:, 0] < -90) | (coords[:, 0] > 90)).any() or ((coords[:, 1] < -180) | (coords[:, 1] > 180)).any():
            return jsonify({'error': 'Latitude must be between -90 and 90 and longitude between -180 and 180'}), 400

        if algorithm == 'dbscan':
            if len(coords) > 5000:
                return jsonify({'error': 'DBSCAN is limited to 5000 points to protect service memory'}), 400
            try:
                eps = float(body.get('eps', 0.5))
            except (TypeError, ValueError):
                return jsonify({'error': 'DBSCAN eps must be numeric'}), 400
            if not np.isfinite(eps) or eps <= 0:
                return jsonify({'error': 'DBSCAN eps must be finite and greater than 0'}), 400
            model = DBSCAN(eps=eps, min_samples=3)
        else:
            try:
                n_clusters = int(body.get('n_clusters', 5))
            except (TypeError, ValueError):
                return jsonify({'error': 'n_clusters must be an integer'}), 400
            if n_clusters < 2 or n_clusters > len(coords):
                return jsonify({'error': f'n_clusters must be between 2 and {len(coords)}'}), 400
            model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)

        labels = model.fit_predict(coords)
        unique_labels, counts = np.unique(labels, return_counts=True)

        clusters = {}
        for label, count in zip(unique_labels.tolist(), counts.tolist()):
            mask = labels == label
            cluster_coords = coords[mask]
            clusters[int(label)] = {
                'size': count,
                'centroid': {
                    'lat': round(float(cluster_coords[:, 0].mean()), 6),
                    'lng': round(float(cluster_coords[:, 1].mean()), 6),
                },
                'bbox': {
                    'min_lat': round(float(cluster_coords[:, 0].min()), 6),
                    'max_lat': round(float(cluster_coords[:, 0].max()), 6),
                    'min_lng': round(float(cluster_coords[:, 1].min()), 6),
                    'max_lng': round(float(cluster_coords[:, 1].max()), 6),
                }
            }

        labeled_points = [
            {**p, 'cluster': int(labels[i])}
            for i, p in enumerate(points)
        ]

        return jsonify({
            'algorithm': algorithm,
            'n_clusters': len(unique_labels),
            'clusters': clusters,
            'points': labeled_points,
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/pivot-compute', methods=['POST'])
def pivot_compute():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        data = body.get('data', [])
        if not isinstance(data, list) or not data or any(not isinstance(row, dict) for row in data):
            return jsonify({'error': 'data must be a non-empty array of objects'}), 400
        row_fields = body.get('rows', [])
        col_fields = body.get('cols', [])
        value_field = body.get('value')
        if not isinstance(value_field, str) or not value_field:
            return jsonify({'error': 'value must be a column name'}), 400
        agg = body.get('agg', 'sum')

        if not isinstance(row_fields, list) or not isinstance(col_fields, list) or any(not isinstance(col, str) for col in row_fields + col_fields):
            return jsonify({'error': 'rows and cols must be lists of column names'}), 400
        if not isinstance(agg, str) or agg not in ('sum', 'mean', 'count', 'min', 'max', 'median'):
            return jsonify({'error': 'agg must be one of: sum, mean, count, min, max, median'}), 400
        if not data or not value_field:
            return jsonify({'error': 'data and value field required'}), 400

        df = df_from_rows(data)
        if value_field not in df.columns:
            return jsonify({'error': f'Column {value_field} not found'}), 400

        group_fields = row_fields + col_fields
        if not group_fields:
            group_fields = [df.columns[0]]

        if any(not isinstance(c, str) or c not in df.columns for c in group_fields):
            return jsonify({'error': 'One or more grouping columns do not exist in the data'}), 400
        valid_cols = list(dict.fromkeys(group_fields))
        if not valid_cols:
            return jsonify({'error': 'No valid grouping columns found'}), 400

        df = df.copy()
        if agg != 'count':
            values = pd.to_numeric(df[value_field], errors='coerce').replace([np.inf, -np.inf], np.nan)
            if values.notna().sum() == 0:
                return jsonify({'error': f'Value column "{value_field}" must contain numeric values for {agg} aggregation'}), 400
            df[value_field] = values
        agg_fn = agg

        value_aggregator = (lambda values: values.sum(min_count=1)) if agg_fn == 'sum' else agg_fn
        grouped = df.groupby(valid_cols, dropna=False)[value_field].agg(value_aggregator).reset_index()

        result_rows = []
        for _, row in grouped.iterrows():
            r = {}
            for c in valid_cols:
                val = row[c]
                if pd.isna(val):
                r[c] = None
            else:
                r[c] = val.item() if hasattr(val, 'item') and callable(val.item) else val
            val = row[value_field]
            r[value_field] = round(float(val), 4) if pd.notna(val) and np.isfinite(float(val)) else None
            result_rows.append(r)

        total_raw = float(df[value_field].sum(min_count=1)) if agg_fn == 'sum' else (float(df[value_field].agg(agg_fn)) if agg_fn != 'count' else float(df[value_field].count()))
        total = round(total_raw, 4) if np.isfinite(total_raw) else None

        return jsonify({
            'rows': result_rows,
            'total': round(total, 4),
            'groupBy': valid_cols,
            'valueField': value_field,
            'aggregation': agg,
            'rowCount': len(result_rows)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/anomaly/multi-method', methods=['POST'])
def anomaly_multi_method():
    """
    Enterprise multi-method anomaly detection.
    Runs Z-score, IQR, Isolation Forest, and DBSCAN simultaneously.
    Returns per-row confidence scores (fraction of methods agreeing),
    chart-ready series for each numeric column, and column-level summaries.
    """
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('rows', [])
        columns = body.get('columns', [])  # specific columns to analyze, or all numeric
        target_col = body.get('target_col')  # primary column for time-series chart
        if not isinstance(rows, list) or len(rows) < 2 or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must contain at least 2 objects'}), 400
        if not isinstance(columns, list) or any(not isinstance(col, str) for col in columns):
            return jsonify({'error': 'columns must be an array of column names'}), 400
        if len(set(columns)) != len(columns):
            return jsonify({'error': 'columns must not contain duplicates'}), 400
        if target_col is not None and not isinstance(target_col, str):
            return jsonify({'error': 'target_col must be a column name'}), 400
        try:
            zscore_threshold = float(body.get('zscore_threshold', 3.0))
            contamination = float(body.get('contamination', 0.05))
        except (TypeError, ValueError):
            return jsonify({'error': 'zscore_threshold and contamination must be numeric'}), 400

        if not np.isfinite(zscore_threshold) or zscore_threshold <= 0:
            return jsonify({'error': 'zscore_threshold must be finite and greater than 0'}), 400
        if not np.isfinite(contamination) or not (0 < contamination <= 0.5):
            return jsonify({'error': 'contamination must be greater than 0 and at most 0.5'}), 400
        df = df_from_rows(rows)

        if columns:
            if not isinstance(columns, list) or any(not isinstance(c, str) or c not in df.columns for c in columns):
                return jsonify({'error': 'columns must be a list of existing column names'}), 400
            numeric_cols = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
        else:
            numeric_cols = list(df.select_dtypes(include=[np.number]).columns)

        if not numeric_cols:
            return jsonify({'error': 'No numeric columns found for anomaly detection'}), 400
        if target_col is not None and target_col not in numeric_cols:
            return jsonify({'error': 'target_col must identify one of the selected numeric columns'}), 400

        # Cap for performance, then replace non-finite values with per-column medians.
        df = df.head(5000).copy()
        usable_numeric_cols = []
        for col in numeric_cols:
            values = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
            if values.notna().sum() == 0:
                continue
            df[col] = values.fillna(values.median())
            usable_numeric_cols.append(col)
        numeric_cols = usable_numeric_cols
        if not numeric_cols:
            return jsonify({'error': 'Selected columns contain no finite numeric observations'}), 400
        n = len(df)

        # ── Method 1: Z-score ─────────────────────────────────────────────────
        zscore_flags = np.zeros(n, dtype=bool)
        zscore_values = {}
        col_stats = {}

        for col in numeric_cols:
            vals = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median() if not df[col].isna().all() else 0)
            mean = vals.mean()
            std = vals.std()
            if std < 1e-9:
                zs = np.zeros(n)
            else:
                zs = np.abs((vals - mean) / std)
            col_flags = zs > zscore_threshold
            zscore_flags |= col_flags
            zscore_values[col] = zs.round(4).tolist()
            q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
            col_stats[col] = {
                'mean': round(float(mean), 4),
                'std': round(float(std), 4),
                'min': round(float(vals.min()), 4),
                'max': round(float(vals.max()), 4),
                'q1': round(float(q1), 4),
                'q3': round(float(q3), 4),
                'iqr': round(float(q3 - q1), 4),
                'zscore_threshold': zscore_threshold,
            }

        # ── Method 2: IQR ─────────────────────────────────────────────────────
        iqr_flags = np.zeros(n, dtype=bool)
        for col in numeric_cols:
            vals = pd.to_numeric(df[col], errors='coerce').fillna(col_stats[col]['mean'])
            q1, q3, iqr = col_stats[col]['q1'], col_stats[col]['q3'], col_stats[col]['iqr']
            if iqr < 1e-9:
                continue
            col_flags = (vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)
            iqr_flags |= col_flags

        # ── Method 3: Isolation Forest ────────────────────────────────────────
        iso_flags = np.zeros(n, dtype=bool)
        iso_scores = np.zeros(n)
        iso_succeeded = False
        try:
            X = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X)
            iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=1)
            iso_preds = iso.fit_predict(X_s)
            iso_scores = iso.decision_function(X_s)
            iso_flags = iso_preds == -1
            iso_succeeded = True
        except Exception:
            pass

        # ── Method 4: DBSCAN ─────────────────────────────────────────────────
        dbscan_flags = np.zeros(n, dtype=bool)
        dbscan_succeeded = False
        dbscan_skip_reason = None
        dbscan_eps_used = None
        dbscan_min_samples_used = None
        # DBSCAN may require quadratic neighborhood memory. Skip it for large
        # datasets while retaining the other anomaly methods.
        DBSCAN_MAX_ROWS = 2000
        if n > DBSCAN_MAX_ROWS:
            dbscan_skip_reason = f'DBSCAN skipped above {DBSCAN_MAX_ROWS} rows to protect service resources; other methods still ran.'
        else:
            try:
                X = df[numeric_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
                scaler2 = StandardScaler()
                X_s2 = scaler2.fit_transform(X)
                from sklearn.neighbors import NearestNeighbors
                dbscan_min_samples_used = min(n, max(3, int(n * 0.01)))
                neighbors = NearestNeighbors(n_neighbors=dbscan_min_samples_used, n_jobs=1)
                neighbor_distances, _ = neighbors.fit(X_s2).kneighbors(X_s2)
                k_distances = neighbor_distances[:, -1]
                dbscan_eps_used = float(np.quantile(k_distances, 0.90))
                if not np.isfinite(dbscan_eps_used) or dbscan_eps_used <= 0:
                    dbscan_eps_used = 1e-6
                db = DBSCAN(eps=dbscan_eps_used, min_samples=dbscan_min_samples_used, n_jobs=1)
                db_labels = db.fit_predict(X_s2)
                dbscan_flags = db_labels == -1
                dbscan_succeeded = True
            except Exception:
                dbscan_skip_reason = 'DBSCAN failed for this dataset; other methods still ran.'

        # ── Aggregate: confidence = fraction of methods agreeing ──────────────
        # Track which methods succeeded — failed methods don't count in denominator
        method_flags = []
        method_names = []
        method_flags.append(zscore_flags); method_names.append('zscore')
        method_flags.append(iqr_flags); method_names.append('iqr')
        
        if iso_succeeded:
            method_flags.append(iso_flags); method_names.append('isolation_forest')
        if dbscan_succeeded:
            method_flags.append(dbscan_flags); method_names.append('dbscan')
        
        methods_matrix = np.stack(method_flags, axis=1)
        n_methods = len(method_flags)
        confidence = methods_matrix.mean(axis=1)  # 0.0 – 1.0 (fraction of successful methods agreeing)
        is_anomaly = confidence > 0.5  # strict majority; ties are not anomalies

        # ── Build anomaly records ─────────────────────────────────────────────
        anomaly_records = []
        for i in np.where(is_anomaly)[0]:
            row_dict = {k: (v.item() if hasattr(v, 'item') else v) for k, v in df.iloc[i].items()}
            methods_hit = []
            if zscore_flags[i]: methods_hit.append('zscore')
            if iqr_flags[i]: methods_hit.append('iqr')
            if iso_flags[i]: methods_hit.append('isolation_forest')
            if dbscan_flags[i]: methods_hit.append('dbscan')

            # Which columns triggered z-score
            affected_cols = [c for c in numeric_cols if zscore_values[c][i] > zscore_threshold]

            anomaly_records.append({
                'row_index': int(i),
                'confidence': round(float(confidence[i]), 4),
                'methods_detected': methods_hit,
                'columns_affected': affected_cols,
                'isolation_score': round(float(iso_scores[i]), 4) if iso_succeeded else None,
                'zscore_by_col': {c: round(float(zscore_values[c][i]), 3) for c in numeric_cols[:5]},
                'row': row_dict,
            })

        # Sort by confidence desc
        anomaly_records.sort(key=lambda x: x['confidence'], reverse=True)

        # ── Chart series for primary (or first) column ────────────────────────
        chart_col = target_col if target_col and target_col in numeric_cols else numeric_cols[0]
        vals = pd.to_numeric(df[chart_col], errors='coerce').fillna(0)
        series = []
        for i, v in enumerate(vals.values):
            series.append({
                'index': i,
                'value': round(float(v), 4),
                'is_anomaly': bool(is_anomaly[i]),
                'confidence': round(float(confidence[i]), 4),
                'zscore': round(float(zscore_values[chart_col][i]), 3),
            })

        # ── Column-level anomaly breakdown ────────────────────────────────────
        col_anomaly_counts = {}
        for col in numeric_cols:
            col_anomaly_counts[col] = int(sum(1 for i in range(n) if zscore_values[col][i] > zscore_threshold))

        # ── Aggregate results ─────────────────────────────────────────────────
        # Report only methods that actually succeeded
        methods_succeeded = ['zscore', 'iqr']
        if iso_succeeded:
            methods_succeeded.append('isolation_forest')
        if dbscan_succeeded:
            methods_succeeded.append('dbscan')

        methods_agreement = {
            'zscore_flagged': int(zscore_flags.sum()),
            'iqr_flagged': int(iqr_flags.sum()),
        }
        if iso_succeeded:
            methods_agreement['isolation_forest_flagged'] = int(iso_flags.sum())
        if dbscan_succeeded:
            methods_agreement['dbscan_flagged'] = int(dbscan_flags.sum())

        return jsonify({
            'methods': methods_succeeded,
            'methods_skipped': ({'dbscan': dbscan_skip_reason} if dbscan_skip_reason else {}),
            'summary': {
                'total_rows': n,
                'anomalies_found': int(is_anomaly.sum()),
                'anomaly_rate': round(float(is_anomaly.mean() * 100), 2),
                'high_confidence': int((confidence >= 0.75).sum()),
                'medium_confidence': int(((confidence > 0.5) & (confidence < 0.75)).sum()),
                'methods_agreement': methods_agreement,
                'column_anomaly_counts': col_anomaly_counts,
                'dbscan_eps_used': round(dbscan_eps_used, 6) if dbscan_succeeded else None,
                'dbscan_min_samples_used': dbscan_min_samples_used if dbscan_succeeded else None,
                'chart_column': chart_col,
            },
            'anomalies': anomaly_records[:200],
            'series': series,
            'col_stats': col_stats,
            'numeric_cols': numeric_cols,
        })
    except Exception as e:
        logger.exception('anomaly/multi-method error')
        return jsonify({'error': 'Internal server error'}), 500


@app.route('/check-syntax', methods=['POST'])
def check_syntax():
    try:
        from checker import run_checks, MAX_PAYLOAD_BYTES
        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        language = body.get('language', 'sql')
        code = body.get('code', '')
        if not isinstance(language, str) or language.strip().lower() not in ('sql', 'python', 'py', 'r'):
            return jsonify({'error': 'language must be one of: sql, python, r'}), 400
        if not isinstance(code, str):
            return jsonify({'error': 'code must be a string'}), 400
        if len(code.encode('utf-8')) > MAX_PAYLOAD_BYTES:
            return jsonify({'error': 'Code exceeds 100 KB limit'}), 413
        if not code.strip():
            return jsonify({'errors': [], 'count': 0, 'language': language.strip().lower()})
        errors = run_checks(language, code)
        return jsonify({'errors': errors, 'count': len(errors), 'language': language})
    except Exception as e:
        logger.exception('check-syntax error')
        return jsonify({'error': 'Internal server error'}), 500


# ── Explainable AI (perturbation-based feature importance) ────────────────────────
# NOTE: This uses Random Forest impurity importance + permutation importance.
# It does NOT use SHAP values. Local explanations use mean-substitution perturbation,
# and contributions may not sum exactly to the prediction.
@app.route('/explain', methods=['POST'])
def explain():
    try:
        from sklearn.inspection import permutation_importance as sk_perm_imp
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import Pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder
        from sklearn.base import clone
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        target_col = body.get('target_col', '')
        if not isinstance(target_col, str) or not target_col:
            return jsonify({'error': 'target_col must be a column name'}), 400
        feature_cols = body.get('feature_cols', [])
        if not isinstance(feature_cols, list) or any(not isinstance(col, str) for col in feature_cols):
            return jsonify({'error': 'feature_cols must be an array of column names'}), 400
        if len(set(feature_cols)) != len(feature_cols):
            return jsonify({'error': 'feature_cols must not contain duplicates'}), 400
        task_type = body.get('task_type', 'auto')
        requested_positive_class = body.get('positive_class')

        df = pd.DataFrame(rows)
        ok, err = validate_df(df, min_rows=10, context='explain')
        if not ok:
            return jsonify({'error': err}), 400
        if target_col not in df.columns:
            return jsonify({'error': f'Target column "{target_col}" not found'}), 400

        df = df.dropna(subset=[target_col]).copy()
        if not feature_cols:
            feature_cols = [c for c in df.columns if c != target_col]
        else:
            unknown_features = [col for col in feature_cols if col not in df.columns or col == target_col]
            if unknown_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {unknown_features}'}), 400
        if not feature_cols:
            return jsonify({'error': 'Need at least one feature column beyond target column'}), 400
        if task_type not in ('auto', 'classification', 'regression'):
            return jsonify({'error': 'task_type must be auto, classification, or regression'}), 400

        X = df[feature_cols].copy()
        y = df[target_col].copy()
        categorical_cols = list(X.select_dtypes(include=['object', 'category', 'bool']).columns)
        numeric_cols = [col for col in feature_cols if col not in categorical_cols]
        for col in categorical_cols:
            X[col] = X[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        for col in numeric_cols:
            X[col] = pd.to_numeric(X[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        empty_features = [col for col in feature_cols if X[col].isna().all()]
        if empty_features:
            feature_cols = [col for col in feature_cols if col not in empty_features]
            X = X[feature_cols].copy()
            categorical_cols = [col for col in categorical_cols if col in feature_cols]
            numeric_cols = [col for col in numeric_cols if col in feature_cols]
        if not feature_cols:
            return jsonify({'error': 'All selected explanation features are empty or invalid'}), 400

        unique_vals = y.nunique()
        if task_type == 'auto':
            y_numeric = pd.to_numeric(y, errors='coerce')
            numeric_mask = y_numeric.notna() & np.isfinite(y_numeric.to_numpy(dtype=float))
            numeric_ratio = float(numeric_mask.mean()) if len(y_numeric) else 0.0
            task_type = 'classification' if (unique_vals <= 10 or numeric_ratio < 0.8) else 'regression'

        positive_class_label = None
        positive_class_idx = None
        if task_type == 'classification':
            le_y = LabelEncoder()
            y_enc = le_y.fit_transform(y.astype(str))
            if len(np.unique(y_enc)) < 2:
                return jsonify({'error': 'Classification requires at least two target classes'}), 400
            class_labels = le_y.classes_.tolist()
            positive_class_label = str(requested_positive_class) if requested_positive_class is not None else str(y.astype(str).value_counts().idxmax())
            if positive_class_label not in class_labels:
                return jsonify({'error': f'positive_class must be one of: {class_labels}'}), 400
            positive_class_idx = class_labels.index(positive_class_label)
            model_estimator = RandomForestClassifier(n_estimators=80, random_state=42)
        else:
            y_numeric = pd.to_numeric(y, errors='coerce')
            valid_target = y_numeric.notna() & np.isfinite(y_numeric.to_numpy(dtype=float))
            if int(valid_target.sum()) < 10:
                return jsonify({'error': 'Regression explanation requires at least 10 finite numeric target values'}), 400
            X = X.loc[valid_target].copy()
            df = df.loc[valid_target].copy()
            y_enc = y_numeric.loc[valid_target].to_numpy(dtype=float)
            model_estimator = RandomForestRegressor(n_estimators=80, random_state=42)

        transformers = []
        if numeric_cols:
            transformers.append(('num', SimpleImputer(strategy='median'), numeric_cols))
        if categorical_cols:
            categorical_pipeline = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=50)),
            ])
            transformers.append(('cat', categorical_pipeline, categorical_cols))
        preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
        model = Pipeline(steps=[('preprocessor', clone(preprocessor)), ('model', clone(model_estimator))])
        model.fit(X, y_enc)

        # Aggregate transformed Random Forest impurity importance back to original columns.
        fitted_preprocessor = model.named_steps['preprocessor']
        transformed_importances = model.named_steps['model'].feature_importances_
        importance_by_feature = {col: 0.0 for col in feature_cols}
        if numeric_cols:
            num_slice = fitted_preprocessor.output_indices_['num']
            for offset, col in enumerate(numeric_cols):
                importance_by_feature[col] += float(transformed_importances[num_slice.start + offset])
        if categorical_cols:
            cat_slice = fitted_preprocessor.output_indices_['cat']
            encoder = fitted_preprocessor.named_transformers_['cat'].named_steps['onehot']
            offset = cat_slice.start
            for col, categories, infrequent in zip(categorical_cols, encoder.categories_, encoder.infrequent_categories_):
                infrequent_count = len(infrequent) if infrequent is not None else 0
                output_count = len(categories) - infrequent_count + (1 if infrequent_count else 0)
                importance_by_feature[col] += float(transformed_importances[offset:offset + output_count].sum())
                offset += output_count
        global_importance = sorted([
            {'feature': col, 'importance': round(float(importance_by_feature[col]), 4), 'pct': round(float(importance_by_feature[col]) * 100, 2)}
            for col in feature_cols
        ], key=lambda x: x['importance'], reverse=True)

        # Permutation importance on a held-out validation sample (no data leakage)
        # For small datasets (≤50 rows), permutation importance is computed on training data
        # and disclosed as such — results are less reliable.
        perm_on_held_out = len(X) > 50
        if perm_on_held_out:
            stratify_labels = y_enc if task_type == 'classification' else None
            if stratify_labels is not None and pd.Series(stratify_labels).value_counts().min() >= 2:
                train_indices, test_indices = stratified_split_indices(y_enc, test_fraction=0.3, random_state=42)
                X_tr, X_te = X.iloc[train_indices], X.iloc[test_indices]
                y_tr, y_te = y_enc[train_indices], y_enc[test_indices]
            else:
                # Singleton classes cannot be stratified; retain a reproducible
                # unstratified holdout and disclose the small-sample limitation.
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y_enc, test_size=0.3, random_state=42
                )
            model_for_perm = Pipeline(steps=[('preprocessor', clone(preprocessor)), ('model', clone(model_estimator))])
            model_for_perm.fit(X_tr, y_tr)
        else:
            X_tr, X_te, y_tr, y_te = X, X, y_enc, y_enc
            model_for_perm = model
        perm = sk_perm_imp(model_for_perm, X_te, y_te, n_repeats=5, random_state=42)
        perm_importance = sorted([
            {'feature': col, 'importance': round(float(m), 4), 'std': round(float(s), 4)}
            for col, m, s in zip(feature_cols, perm.importances_mean, perm.importances_std)
        ], key=lambda x: x['importance'], reverse=True)

        # Local explanations use numeric means and original-category modes.
        # These perturbation explanations are not SHAP.
        local_explanations = []
        X_baselines = {}
        for col in feature_cols:
            if col in categorical_cols:
                mode_values = X[col].mode()
                X_baselines[col] = mode_values.iloc[0] if not mode_values.empty else '__MISSING__'
            else:
                X_baselines[col] = float(pd.to_numeric(X[col], errors='coerce').mean())
        local_row_indices = np.linspace(0, len(X) - 1, min(5, len(X)), dtype=int)
        for i in local_row_indices:
            row_x = X.iloc[[i]]
            predicted_class_label = None
            if task_type == 'classification':
                predicted_class = model.predict(row_x)[0]
                class_index = list(model.named_steps['model'].classes_).index(predicted_class)
                pred = float(model.predict_proba(row_x)[0][class_index])
                predicted_class_label = str(le_y.inverse_transform([int(predicted_class)])[0])
            else:
                pred = float(model.predict(row_x)[0])
            contribs = []
            for col in feature_cols:
                perturbed = row_x.copy()
                perturbed[col] = X_baselines[col]
                if task_type == 'classification':
                    perturbed_score = float(model.predict_proba(perturbed)[0][class_index])
                else:
                    perturbed_score = float(model.predict(perturbed)[0])
                delta = pred - perturbed_score
                raw_value = row_x[col].iloc[0]
                if pd.isna(raw_value):
                    display_value = None
                elif col in categorical_cols:
                    display_value = str(raw_value)
                elif hasattr(raw_value, 'item'):
                    display_value = raw_value.item()
                else:
                    display_value = float(raw_value)
                contribs.append({'feature': col, 'value': display_value, 'contribution': round(delta, 4)})
            contribs.sort(key=lambda x: abs(x['contribution']), reverse=True)
            local_result = {
                'row': i,
                'prediction': round(pred, 4),
                'actual': str(df[target_col].iloc[i]),
                'contributions': contribs[:8],
            }
            if predicted_class_label is not None:
                local_result['predicted_class'] = predicted_class_label
                local_result['prediction_kind'] = 'predicted_class_probability'
            local_explanations.append(local_result)

        # Partial dependence is only valid for numeric features; interpolating
        # encoded category IDs would generate nonexistent category values.
        top3 = [g['feature'] for g in global_importance if g['feature'] in numeric_cols][:3]
        partial_dependence = {}
        for feat in top3:
            feat_min, feat_max = float(X[feat].min()), float(X[feat].max())
            if feat_min == feat_max:
                continue
            vals = np.linspace(feat_min, feat_max, 20)
            X_tmp = X.copy()
            pdp = []
            for v in vals:
                X_tmp[feat] = v
                if task_type == 'classification':
                    pdp.append(round(float(model.predict_proba(X_tmp)[:, positive_class_idx].mean()), 4))
                else:
                    pdp.append(round(float(model.predict(X_tmp).mean()), 4))
            partial_dependence[feat] = [{'x': round(float(v), 4), 'y': p} for v, p in zip(vals, pdp)]

        return jsonify({
            'global_importance': global_importance,
            'permutation_importance': perm_importance,
            'local_explanations': local_explanations,
            'partial_dependence': partial_dependence,
            'partial_dependence_target': positive_class_label if task_type == 'classification' else (target_col if task_type == 'regression' else None),
            'model': 'RandomForest',
            'method': 'perturbation_based',  # NOT SHAP
            'methodology_notes': [
                'Global importance: Random Forest impurity (MDI), aggregated from one-hot columns; still susceptible to split-selection bias',
                'Permutation importance: computed on held-out validation split (no data leakage) for datasets >50 rows; for smaller datasets, computed on training data (less reliable)',
                'Local explanations: numeric mean-substitution and categorical mode-substitution perturbations — contributions may not sum exactly to prediction',
                'Partial dependence: classification uses the selected class probability; regression uses the predicted numeric value; categorical features are excluded',
                'This is NOT SHAP. Values are approximations for directional insight only.',
            ],
            'task_type': task_type,
            'n_features': len(feature_cols),
            'n_rows': len(df),
        })
    except Exception as e:
        logger.exception('explain error')
        return jsonify({'error': 'Internal server error'}), 500


# ── Bias & Fairness Checks ────────────────────────────────────────────────────
def _detect_high_cardinality(df, col, max_categories=10):
    """Detect if a column has too many unique values to be a meaningful protected attribute."""
    nunique = df[col].nunique()
    total = len(df)
    if nunique > max_categories and nunique / total > 0.5:
        return True, nunique, total
    return False, nunique, total

def _bin_numeric_protected(df, col, n_bins=3):
    """Bin a numeric protected column into meaningful categories.
    Returns (binned_series, success). On failure, returns (None, False).
    """
    try:
        # Use rank-based binning to avoid duplicate-edge failures
        binned = pd.qcut(df[col].rank(method='first'), q=n_bins, labels=[f'Low_{col}', f'Medium_{col}', f'High_{col}'][:n_bins], duplicates='drop')
        return binned.astype(str), True
    except Exception:
        return None, False

@app.route('/bias-check', methods=['POST'])
def bias_check():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        target_col = body.get('target_col', '')
        protected_col = body.get('protected_col', '')
        if not isinstance(target_col, str) or not target_col or not isinstance(protected_col, str) or not protected_col:
            return jsonify({'error': 'target_col and protected_col must be column names'}), 400
        if target_col == protected_col:
            return jsonify({'error': 'target_col and protected_col must be different columns'}), 400
        feature_cols = body.get('feature_cols', [])
        if not isinstance(feature_cols, list) or any(not isinstance(col, str) for col in feature_cols):
            return jsonify({'error': 'feature_cols must be an array of column names'}), 400
        if len(set(feature_cols)) != len(feature_cols):
            return jsonify({'error': 'feature_cols must not contain duplicates'}), 400
        positive_class = body.get('positive_class', '')  # Required for multiclass targets
        if positive_class is not None:
            positive_class = str(positive_class)

        df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
        ok, err = validate_df(df, min_rows=20, context='bias_check')
        if not ok:
            return jsonify({'error': err}), 400
        if target_col not in df.columns:
            return jsonify({'error': f'Target column "{target_col}" not found'}), 400
        if protected_col not in df.columns:
            return jsonify({'error': f'Protected column "{protected_col}" not found'}), 400
        if target_col == protected_col:
            return jsonify({'error': 'Target and protected column must differ'}), 400

        # Detect high-cardinality numeric protected attribute BEFORE cleaning
        is_high_card, nunique, total = _detect_high_cardinality(df, protected_col)
        protected_was_binned = False
        if is_high_card:
            if pd.api.types.is_numeric_dtype(df[protected_col]):
                # Auto-bin numeric protected attribute
                binned, ok = _bin_numeric_protected(df, protected_col)
                if ok:
                    df[protected_col] = binned
                    protected_was_binned = True
                else:
                    return jsonify({
                        'error': f'Protected column "{protected_col}" has {nunique} unique values out of {total} rows (high cardinality). Could not bin into meaningful groups. Choose a categorical column with few unique values (e.g. gender, region, category).',
                        'high_cardinality': True,
                        'n_unique': nunique,
                        'total_rows': total,
                    }), 400
            else:
                return jsonify({
                    'error': f'Protected column "{protected_col}" has {nunique} unique values out of {total} rows (high cardinality). Fairness comparison requires meaningful groups with sufficient observations. Choose a categorical column with few unique values (e.g. gender, region, category).',
                    'high_cardinality': True,
                    'n_unique': nunique,
                    'total_rows': total,
                }), 400

        # Clean the dataframe FIRST, then derive target labels from cleaned data
        # This prevents row misalignment between y_raw and the feature matrix
        df = df.dropna(subset=[target_col, protected_col]).copy()
        if len(df) < 20:
            return jsonify({'error': 'Need at least 20 valid rows after filtering missing values'}), 400

        # Validate target is binary (after cleaning)
        y_raw = df[target_col].astype(str)
        unique_classes = y_raw.unique()
        if len(unique_classes) != 2:
            if not positive_class or positive_class not in unique_classes:
                return jsonify({
                    'error': f'Target column "{target_col}" has {len(unique_classes)} unique values ({list(unique_classes)}). Bias check requires a binary target. Specify positive_class to binarize, or choose a binary target column.'
                }), 400
            # Binarize: positive_class → 1, everything else → 0
            y_binary_raw = (y_raw == positive_class).astype(int)
        else:
            if positive_class and positive_class not in unique_classes:
                return jsonify({'error': f'positive_class "{positive_class}" is not present in the target column'}), 400
            y_binary_raw = None  # Will encode below

        if not feature_cols:
            feature_cols = [c for c in df.columns if c not in [target_col, protected_col]]
        else:
            invalid_features = [col for col in feature_cols if col not in df.columns or col in (target_col, protected_col)]
            if invalid_features:
                return jsonify({'error': f'Unknown or disallowed feature columns: {invalid_features}'}), 400
        if not feature_cols:
            return jsonify({'error': 'Need at least one feature column beyond target and protected columns'}), 400

        # Never include protected column as a feature
        feature_cols = [c for c in feature_cols if c != protected_col]
        if not feature_cols:
            return jsonify({'error': 'All feature columns are the protected column or target'}), 400

        X = df[feature_cols].copy()
        feature_cols = [col for col in feature_cols if X[col].notna().any()]
        if not feature_cols:
            return jsonify({'error': 'Selected feature columns contain no usable observations'}), 400
        X = X[feature_cols].copy()
        categorical_cols = list(X.select_dtypes(include=['object', 'category', 'bool']).columns)
        numeric_cols = [col for col in feature_cols if col not in categorical_cols]
        for col in categorical_cols:
            X[col] = X[col].map(lambda value: str(value) if pd.notna(value) else np.nan)
        numeric_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
        categorical_pipeline = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=50)),
        ])
        transformers = []
        if numeric_cols:
            transformers.append(('num', numeric_pipeline, numeric_cols))
        if categorical_cols:
            transformers.append(('cat', categorical_pipeline, categorical_cols))
        preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')

        # Determine positive class and binarize target from CLEANED data
        if y_binary_raw is not None:
            # Multiclass target binarized by positive_class
            y_binary = y_binary_raw
            pos_class_str = positive_class
        else:
            # Binary target: use specified positive class or default to most frequent
            if positive_class and positive_class in unique_classes:
                pos_class_str = positive_class
            else:
                class_counts = y_raw.value_counts()
                # Default to minority class (least frequent) as the positive class,
                # since fairness analysis typically focuses on the underrepresented group
                pos_class_str = class_counts.idxmin()

            le_y = LabelEncoder()
            y_enc = le_y.fit_transform(y_raw)
            pos_label_enc = int(le_y.transform([pos_class_str])[0])
            y_binary = (y_enc == pos_label_enc).astype(int)

        # Train/test split for fair evaluation
        from sklearn.model_selection import train_test_split
        if len(df) < 40:
            return jsonify({'error': 'Need at least 40 rows for reliable bias check with train/test split'}), 400

        class_counts = pd.Series(y_binary).value_counts()
        test_count = int(np.ceil(len(df) * 0.3))
        train_count = len(df) - test_count
        if len(class_counts) != 2 or class_counts.min() < 2 or test_count < 2 or train_count < 2:
            return jsonify({'error': 'Bias check requires at least two observations in each target class and enough rows for both stratified partitions'}), 400

        try:
            X_train, X_test, y_train, y_test, groups_train, groups_test = train_test_split(
                X, y_binary, df[protected_col].values, test_size=0.3, random_state=42, stratify=y_binary
            )
        except ValueError:
            return jsonify({'error': 'Unable to create a stratified train/test split. Add more observations to each target class.'}), 400

        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', RandomForestClassifier(n_estimators=80, random_state=42)),
        ])
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # pandas.unique supports mixed protected-group labels (e.g. numeric IDs
        # and string categories) without NumPy's cross-type sorting failure.
        groups = pd.unique(groups_test)
        group_metrics = []
        min_group_size = float('inf')
        for grp in groups:
            mask = (groups_test == grp)
            grp_y = y_test[mask]
            grp_pred = y_pred[mask]
            if len(grp_pred) == 0:
                continue
            count = int(mask.sum())
            min_group_size = min(min_group_size, count)
            pos_rate = float(grp_pred.mean())
            tpr_denom = int(grp_y.sum())
            fpr_denom = int(len(grp_y) - grp_y.sum())
            tpr = float(((grp_pred == 1) & (grp_y == 1)).sum() / tpr_denom) if tpr_denom > 0 else None
            fpr = float(((grp_pred == 1) & (grp_y == 0)).sum() / fpr_denom) if fpr_denom > 0 else None
            acc = float((grp_pred == grp_y).mean())
            group_metrics.append({
                'group': str(grp),
                'count': count,
                'positive_rate': round(max(0.0, min(1.0, pos_rate)), 4),
                'true_positive_rate': round(max(0.0, min(1.0, tpr)), 4) if tpr is not None else None,
                'false_positive_rate': round(max(0.0, min(1.0, fpr)), 4) if fpr is not None else None,
                'accuracy': round(max(0.0, min(1.0, acc)), 4),
            })

        # Validate group sizes
        insufficient_groups = [g for g in group_metrics if g['count'] < 5]
        insufficient_data = len(insufficient_groups) > 0

        pos_rates = [g['positive_rate'] for g in group_metrics]
        tprs = [g['true_positive_rate'] for g in group_metrics if g['true_positive_rate'] is not None]
        fprs = [g['false_positive_rate'] for g in group_metrics if g['false_positive_rate'] is not None]
        max_pos, min_pos = (max(pos_rates), min(pos_rates)) if pos_rates else (1.0, 1.0)

        # Clamp to valid range [0, 1]
        max_pos = max(0.0, min(1.0, max_pos))
        min_pos = max(0.0, min(1.0, min_pos))

        # Zero positive rate across all groups → disparate impact undefined
        all_zero_rates = max_pos == 0.0
        if all_zero_rates:
            disparate_impact = None
        else:
            disparate_impact = round(min_pos / max_pos, 4) if max_pos > 0 else None
        disparate_impact = max(0.0, min(1.0, disparate_impact)) if disparate_impact is not None else None
        dp_diff = round(max_pos - min_pos, 4)
        dp_diff = max(0.0, min(1.0, dp_diff))

        # Equalized odds: max difference in TPR AND FPR across groups (only where defined)
        # If fewer than 2 groups have defined rates, the difference is undefined (None), not 0
        expected_group_count = len(group_metrics)
        if expected_group_count >= 2 and len(tprs) == expected_group_count:
            tpr_diff = round(max(tprs) - min(tprs), 4)
        else:
            tpr_diff = None  # Undefined if any group has no positive outcomes
        if expected_group_count >= 2 and len(fprs) == expected_group_count:
            fpr_diff = round(max(fprs) - min(fprs), 4)
        else:
            fpr_diff = None  # Undefined if any group has no negative outcomes

        # Equalized odds is undefined if either TPR or FPR difference is undefined
        if tpr_diff is not None and fpr_diff is not None:
            eo_diff = round(max(tpr_diff, fpr_diff), 4)
            eo_diff = max(0.0, min(1.0, eo_diff))
        else:
            eo_diff = None  # Undefined

        fairness_score = int(max(0, min(100, 100 - dp_diff * 100 - (eo_diff or 0) * 50)))
        if insufficient_data:
            verdict = 'INSUFFICIENT_DATA'
        elif all_zero_rates:
            verdict = 'INSUFFICIENT_DATA'
        elif eo_diff is None or tpr_diff is None or fpr_diff is None:
            verdict = 'INSUFFICIENT_DATA'
        else:
            di_ok = disparate_impact is not None and disparate_impact >= 0.8
            di_low_ok = disparate_impact is not None and disparate_impact >= 0.6
            verdict = 'FAIR' if di_ok and dp_diff < 0.1 and eo_diff < 0.1 else ('POTENTIAL_BIAS' if di_low_ok else 'BIASED')

        recs = []
        if insufficient_data:
            recs.append('Insufficient data: some groups have fewer than 5 observations. Results may be unreliable. Collect more data or choose a protected attribute with larger groups.')
        if all_zero_rates:
            recs.append('Degenerate result: all groups have zero positive prediction rate. Fairness metrics are undefined — no meaningful comparison can be made.')
        if eo_diff is None and not insufficient_data and not all_zero_rates:
            recs.append('Equalized-odds comparison is unavailable because at least one group has no positive or no negative outcomes in the evaluation split.')
        if protected_was_binned:
            recs.append(f'Protected column "{protected_col}" was auto-binned into categories because it had too many unique values ({nunique}). Review binning for appropriateness.')
        if disparate_impact is not None and disparate_impact < 0.8 and not insufficient_data and not all_zero_rates:
            recs.append(f'Disparate impact {disparate_impact:.2f} < 0.8. Reweight samples for "{protected_col}" groups.')
        if dp_diff > 0.1 and not insufficient_data and not all_zero_rates:
            recs.append(f'Demographic parity diff {dp_diff:.2f}. Apply post-processing calibration or fairness-aware algorithm.')
        if eo_diff > 0.1 and not insufficient_data and not all_zero_rates:
            recs.append(f'Equalized odds diff {eo_diff:.2f} (TPR diff: {tpr_diff:.2f}, FPR diff: {fpr_diff:.2f}). Consider threshold optimization per group.')
        if not recs:
            recs.append('No significant bias detected. Monitor continuously as new data arrives.')

        return jsonify({
            'group_metrics': group_metrics,
            'fairness_summary': {
                'disparate_impact': disparate_impact,
                'demographic_parity_diff': dp_diff,
                'equalized_odds_diff': eo_diff,
                'true_positive_rate_diff': tpr_diff,
                'false_positive_rate_diff': fpr_diff,
                'overall_positive_rate': round(max(0.0, min(1.0, float(y_pred.mean()))), 4),
                'positive_class': pos_class_str,
                'fairness_score': fairness_score,
                'fairness_score_valid': bool(not insufficient_data and not all_zero_rates and eo_diff is not None),
                'equalized_odds_defined': eo_diff is not None,
                'verdict': verdict,
                'insufficient_data': insufficient_data,
                'protected_was_binned': protected_was_binned,
                'degenerate_zero_rates': all_zero_rates,
            },
            'recommendations': recs,
            'protected_col': protected_col,
            'target_col': target_col,
            'n_groups': len(group_metrics),
            'n_rows': len(df),
            'min_group_size': int(min_group_size) if min_group_size != float('inf') else 0,
        })
    except Exception as e:
        logger.exception('bias-check error')
        return jsonify({'error': 'Internal server error'}), 500


# ── Synthetic Data Generator ──────────────────────────────────────────────────
def _get_template_schema(template):
    templates = {
        'sales': [
            {'name': 'sale_id', 'type': 'id', 'params': {'prefix': 'SALE', 'start': 1000}},
            {'name': 'date', 'type': 'date', 'params': {'start': '2024-01-01', 'end': '2024-12-31'}},
            {'name': 'region', 'type': 'categorical', 'params': {'categories': ['North','South','East','West','Central'], 'weights': [0.25,0.20,0.20,0.20,0.15]}},
            {'name': 'product', 'type': 'categorical', 'params': {'categories': ['Widget A','Widget B','Gadget X','Gadget Y','Service Pro']}},
            {'name': 'channel', 'type': 'categorical', 'params': {'categories': ['Online','Retail','Direct','Wholesale']}},
            {'name': 'quantity', 'type': 'integer', 'params': {'distribution': 'poisson', 'lambda': 25}},
            {'name': 'unit_price', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 150, 'std': 80}},
            {'name': 'discount', 'type': 'float', 'params': {'distribution': 'uniform', 'min': 0, 'max': 0.3}},
            {'name': 'revenue', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 5000, 'std': 2000}},
            {'name': 'cost', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 2500, 'std': 1000}},
            {'name': 'profit', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 2500, 'std': 1500}},
            {'name': 'customer_id', 'type': 'integer', 'params': {'distribution': 'uniform', 'min': 1000, 'max': 9999}},
        ],
        'hr': [
            {'name': 'employee_id', 'type': 'id', 'params': {'prefix': 'EMP', 'start': 1001}},
            {'name': 'department', 'type': 'categorical', 'params': {'categories': ['Engineering','Sales','Marketing','HR','Finance','Operations']}},
            {'name': 'job_level', 'type': 'categorical', 'params': {'categories': ['Junior','Mid','Senior','Lead','Manager','Director'], 'weights': [0.25,0.30,0.25,0.10,0.07,0.03]}},
            {'name': 'gender', 'type': 'categorical', 'params': {'categories': ['M','F','Non-binary'], 'weights': [0.52,0.45,0.03]}},
            {'name': 'age', 'type': 'integer', 'params': {'distribution': 'normal', 'mean': 35, 'std': 8}},
            {'name': 'tenure_years', 'type': 'float', 'params': {'distribution': 'exponential', 'scale': 3}},
            {'name': 'salary', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 75000, 'std': 25000}},
            {'name': 'performance_score', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 3.5, 'std': 0.8}},
            {'name': 'attrition', 'type': 'boolean', 'params': {'true_rate': 0.16}},
        ],
        'iot': [
            {'name': 'sensor_id', 'type': 'categorical', 'params': {'categories': [f'SENSOR_{i:03d}' for i in range(1, 21)]}},
            {'name': 'timestamp', 'type': 'date', 'params': {'start': '2024-01-01', 'end': '2024-12-31'}},
            {'name': 'temperature', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 22, 'std': 5}},
            {'name': 'humidity', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 55, 'std': 15}},
            {'name': 'pressure', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 1013, 'std': 10}},
            {'name': 'cpu_usage', 'type': 'float', 'params': {'distribution': 'uniform', 'min': 5, 'max': 95}},
            {'name': 'memory_mb', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 4096, 'std': 1024}},
            {'name': 'alert', 'type': 'boolean', 'params': {'true_rate': 0.05}},
        ],
        'ecommerce': [
            {'name': 'order_id', 'type': 'id', 'params': {'prefix': 'ORD', 'start': 10000}},
            {'name': 'order_date', 'type': 'date', 'params': {'start': '2024-01-01', 'end': '2024-12-31'}},
            {'name': 'customer_segment', 'type': 'categorical', 'params': {'categories': ['New','Returning','VIP','At-Risk'], 'weights': [0.35,0.40,0.15,0.10]}},
            {'name': 'product_category', 'type': 'categorical', 'params': {'categories': ['Electronics','Clothing','Home','Sports','Books','Beauty']}},
            {'name': 'order_value', 'type': 'float', 'params': {'distribution': 'exponential', 'scale': 80}},
            {'name': 'items_count', 'type': 'integer', 'params': {'distribution': 'poisson', 'lambda': 3}},
            {'name': 'shipping_days', 'type': 'integer', 'params': {'distribution': 'uniform', 'min': 1, 'max': 14}},
            {'name': 'returned', 'type': 'boolean', 'params': {'true_rate': 0.12}},
            {'name': 'rating', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 4.0, 'std': 0.8}},
        ],
        'finance': [
            {'name': 'date', 'type': 'date', 'params': {'start': '2024-01-01', 'end': '2024-12-31'}},
            {'name': 'symbol', 'type': 'categorical', 'params': {'categories': ['AAPL','GOOGL','MSFT','AMZN','TSLA','META','NVDA','AMD']}},
            {'name': 'open', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 200, 'std': 50}},
            {'name': 'high', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 210, 'std': 52}},
            {'name': 'low', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 190, 'std': 48}},
            {'name': 'close', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 200, 'std': 50}},
            {'name': 'volume', 'type': 'integer', 'params': {'distribution': 'poisson', 'lambda': 1000000}},
            {'name': 'market_cap_b', 'type': 'float', 'params': {'distribution': 'normal', 'mean': 500, 'std': 300}},
        ],
    }
    return templates.get(template, [])


@app.route('/synthetic/templates', methods=['GET', 'POST'])
def synthetic_templates():
    return jsonify([
        {'id': 'sales', 'name': 'Sales Data', 'description': '12 columns incl. date, region, product, channel, revenue, profit', 'columns': 12},
        {'id': 'hr', 'name': 'HR Analytics', 'description': '9 columns incl. department, gender, salary, performance, attrition', 'columns': 9},
        {'id': 'iot', 'name': 'IoT Telemetry', 'description': '8 columns incl. sensor_id, temperature, humidity, pressure, alerts', 'columns': 8},
        {'id': 'ecommerce', 'name': 'E-Commerce Orders', 'description': '9 columns incl. segment, category, order_value, rating, returns', 'columns': 9},
        {'id': 'finance', 'name': 'Financial OHLCV', 'description': '8 columns incl. symbol, open, high, low, close, volume', 'columns': 8},
    ])


@app.route('/synthetic/generate', methods=['POST'])
def synthetic_generate():
    try:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        schema = body.get('schema', [])
        raw_n_rows = body.get('n_rows', 100)
        raw_seed = body.get('seed', 42)
        def is_integer_input(value):
            return not isinstance(value, bool) and (
                isinstance(value, (int, np.integer)) or
                (isinstance(value, str) and value.strip().lstrip('-').isdigit())
            )
        if not is_integer_input(raw_n_rows) or not is_integer_input(raw_seed):
            return jsonify({'error': 'n_rows and seed must be integers'}), 400
        n_rows, seed = int(raw_n_rows), int(raw_seed)
        template = body.get('template')
        if not 1 <= n_rows <= 50000:
            return jsonify({'error': 'n_rows must be between 1 and 50000'}), 400
        if not 0 <= seed <= 2**32 - 1:
            return jsonify({'error': 'seed must be between 0 and 4294967295'}), 400
        if template:
            if template not in ('sales', 'hr', 'iot', 'ecommerce', 'finance'):
                return jsonify({'error': 'Unknown synthetic data template'}), 400
            schema = _get_template_schema(template)
        if not isinstance(schema, list) or not schema or len(schema) > 100:
            return jsonify({'error': 'Provide a schema array containing between 1 and 100 columns, or a valid template'}), 400
        if n_rows * len(schema) > 1000000:
            return jsonify({'error': 'Requested output exceeds the 1,000,000-cell generation limit; reduce rows or columns'}), 400

        allowed_types = {'numeric', 'integer', 'float', 'categorical', 'date', 'boolean', 'id'}
        allowed_distributions = {'uniform', 'normal', 'poisson', 'exponential'}
        names = []
        for spec in schema:
            if not isinstance(spec, dict):
                return jsonify({'error': 'Each schema column must be an object'}), 400
            name = spec.get('name')
            dtype = spec.get('type', 'numeric')
            params = spec.get('params', {})
            if not isinstance(name, str) or not name.strip() or len(name) > 128:
                return jsonify({'error': 'Each schema column needs a non-empty name of at most 128 characters'}), 400
            if name in names:
                return jsonify({'error': f'Duplicate schema column name: {name}'}), 400
            names.append(name)
            if not isinstance(dtype, str) or dtype not in allowed_types or not isinstance(params, dict):
                return jsonify({'error': f'Invalid type or params for column {name}'}), 400
            if dtype in ('numeric', 'integer', 'float'):
                dist = spec.get('distribution') or params.get('distribution', 'uniform')
                if not isinstance(dist, str) or dist not in allowed_distributions:
                    return jsonify({'error': f'Unsupported distribution for column {name}'}), 400
                keys = {'uniform': ('min', 'max'), 'normal': ('mean', 'std'), 'poisson': ('lambda',), 'exponential': ('scale',)}[dist]
                try:
                    values = [float(params.get(k, {'min': 0, 'max': 100, 'mean': 0, 'std': 1, 'lambda': 5, 'scale': 1}[k])) for k in keys]
                except (TypeError, ValueError, OverflowError):
                    return jsonify({'error': f'Invalid numeric distribution parameters for {name}'}), 400
                if not all(np.isfinite(v) for v in values):
                    return jsonify({'error': f'Distribution parameters for {name} must be finite'}), 400
                if (dist == 'uniform' and values[0] >= values[1]) or (dist in ('normal', 'exponential') and values[-1] < 0) or (dist == 'poisson' and values[0] < 0):
                    return jsonify({'error': f'Invalid distribution parameter range for {name}'}), 400
                try:
                    missing_rate = float(params.get('missing_rate', 0))
                except (TypeError, ValueError, OverflowError):
                    return jsonify({'error': f'missing_rate for {name} must be between 0 and 1'}), 400
                if not np.isfinite(missing_rate) or not 0 <= missing_rate <= 1:
                    return jsonify({'error': f'missing_rate for {name} must be between 0 and 1'}), 400
            elif dtype == 'categorical':
                cats = params.get('categories', ['A', 'B', 'C'])
                weights = params.get('weights')
                if not isinstance(cats, list) or not cats or len(cats) > 1000 or any(not isinstance(value, (str, int, float, bool)) or (isinstance(value, float) and not np.isfinite(value)) for value in cats):
                    return jsonify({'error': f'categories for {name} must be a non-empty list of at most 1000 scalar values'}), 400
                if weights is not None:
                    try:
                        weights = np.asarray(weights, dtype=float)
                    except (TypeError, ValueError):
                        return jsonify({'error': f'weights for {name} must be finite non-negative values matching categories'}), 400
                    if weights.ndim != 1 or len(weights) != len(cats) or not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
                        return jsonify({'error': f'weights for {name} must be finite non-negative values matching categories and have a positive sum'}), 400
            elif dtype == 'date':
                try:
                    start_date = pd.Timestamp(params.get('start', '2024-01-01'))
                    end_date = pd.Timestamp(params.get('end', '2024-12-31'))
                    if pd.isna(start_date) or pd.isna(end_date) or end_date < start_date:
                        raise ValueError('invalid date range')
                except Exception:
                    return jsonify({'error': f'Date range for {name} must contain valid dates with end on or after start'}), 400
            elif dtype == 'boolean':
                try:
                    rate = float(params.get('true_rate', 0.5))
                except (TypeError, ValueError, OverflowError):
                    return jsonify({'error': f'true_rate for {name} must be between 0 and 1'}), 400
                if not np.isfinite(rate) or not 0 <= rate <= 1:
                    return jsonify({'error': f'true_rate for {name} must be between 0 and 1'}), 400

        rng = np.random.default_rng(seed)
        col_data = {}
        for spec in schema:
            name = spec.get('name', 'col')
            dtype = spec.get('type', 'numeric')
            dist = spec.get('distribution') or spec.get('params', {}).get('distribution', 'uniform')
            p = spec.get('params', {})

            if dtype in ('numeric', 'integer', 'float'):
                if dist == 'normal':
                    data = rng.normal(p.get('mean', 0), p.get('std', 1), n_rows)
                elif dist == 'poisson':
                    data = rng.poisson(p.get('lambda', 5), n_rows).astype(float)
                elif dist == 'exponential':
                    data = rng.exponential(p.get('scale', 1), n_rows)
                else:
                    data = rng.uniform(p.get('min', 0), p.get('max', 100), n_rows)
                if dtype == 'integer':
                    data = np.round(data).astype(int).tolist()
                else:
                    data = np.round(data, 4).tolist()
                miss = p.get('missing_rate', 0)
                if miss > 0:
                    for i in range(n_rows):
                        if rng.random() < miss:
                            data[i] = None
                col_data[name] = data

            elif dtype == 'categorical':
                cats = p.get('categories', ['A', 'B', 'C'])
                wts = p.get('weights')
                if wts:
                    wts = np.array(wts, dtype=float); wts /= wts.sum()
                col_data[name] = rng.choice(cats, n_rows, p=wts).tolist()

            elif dtype == 'date':
                s = pd.Timestamp(p.get('start', '2024-01-01'))
                e = pd.Timestamp(p.get('end', '2024-12-31'))
                # Include the configured end date; randint's upper bound is exclusive.
                days = int((e - s).days) + 1
                offs = np.sort(rng.integers(0, days, n_rows))
                col_data[name] = [(s + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d') for d in offs]

            elif dtype == 'boolean':
                col_data[name] = (rng.random(n_rows) < p.get('true_rate', 0.5)).tolist()

            elif dtype == 'id':
                prefix = p.get('prefix', 'ID')
                raw_start = p.get('start', 1000)
                if not isinstance(prefix, str) or len(prefix) > 32 or not is_integer_input(raw_start):
                    return jsonify({'error': f'ID prefix/start parameters for {name} are invalid'}), 400
                start_val = int(raw_start)
                col_data[name] = [f'{prefix}_{start_val + i}' for i in range(n_rows)]
            else:
                col_data[name] = [f'{name}_{i}' for i in range(n_rows)]

        # ── Enforce column relationships for synthetic templates ─────────────
        # Sales: revenue = quantity × unit_price × (1 − discount), profit = revenue − cost
        if template == 'sales' and all(c in col_data for c in ['quantity', 'unit_price', 'discount', 'revenue', 'cost', 'profit']):
            for i in range(n_rows):
                q = col_data['quantity'][i]
                up = col_data['unit_price'][i]
                disc = col_data['discount'][i]
                if q is not None and up is not None and disc is not None:
                    col_data['revenue'][i] = round(q * up * (1 - disc), 2)
                    if col_data['cost'][i] is not None:
                        col_data['profit'][i] = round(col_data['revenue'][i] - col_data['cost'][i], 2)

        # Finance: high >= max(open, close), low <= min(open, close)
        if template == 'finance' and all(c in col_data for c in ['open', 'high', 'low', 'close']):
            for i in range(n_rows):
                o = col_data['open'][i]
                c = col_data['close'][i]
                h = col_data['high'][i]
                l = col_data['low'][i]
                if o is not None and c is not None:
                    mx = max(o, c)
                    mn = min(o, c)
                    if h is not None:
                        col_data['high'][i] = round(max(h, mx) + 1, 2)
                    if l is not None:
                        col_data['low'][i] = round(min(l, mn) - 1, 2)

        col_names = list(col_data.keys())
        rows = [{c: col_data[c][i] for c in col_names} for i in range(n_rows)]

        stats = {}
        for spec in schema:
            name = spec.get('name', 'col')
            if name not in col_data:
                continue
            vals = [v for v in col_data[name] if v is not None]
            if spec.get('type') in ('numeric', 'integer', 'float') and vals:
                arr = np.array([float(v) for v in vals])
                stats[name] = {'min': round(float(arr.min()), 2), 'max': round(float(arr.max()), 2), 'mean': round(float(arr.mean()), 2), 'std': round(float(arr.std()), 2)}
            elif vals:
                from collections import Counter
                stats[name] = dict(Counter(str(v) for v in vals).most_common(5))

        return jsonify({'rows': rows, 'n_rows': n_rows, 'schema': schema, 'stats': stats, 'template': template})
    except Exception:
        logger.exception('synthetic generation error')
        return jsonify({'error': 'Synthetic data generation failed. Check the schema and distribution parameters.'}), 500


# ── Model Performance Benchmark ───────────────────────────────────────────────
@app.route('/benchmark', methods=['POST'])
def benchmark():
    try:
        from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
        from sklearn.svm import SVC, SVR
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
        from sklearn.linear_model import Ridge, Lasso
        from sklearn.pipeline import Pipeline
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        target_col = body.get('target_col', '')
        if not isinstance(target_col, str) or not target_col:
            return jsonify({'error': 'target_col must be a column name'}), 400
        feature_cols = body.get('feature_cols', [])
        if not isinstance(feature_cols, list) or any(not isinstance(col, str) for col in feature_cols):
            return jsonify({'error': 'feature_cols must be an array of column names'}), 400
        if len(set(feature_cols)) != len(feature_cols):
            return jsonify({'error': 'feature_cols must not contain duplicates'}), 400
        task_type = body.get('task_type', 'auto')
        try:
            max_workers = int(body.get('max_workers', 1))
        except (TypeError, ValueError):
            return jsonify({'error': 'max_workers must be an integer between 1 and 4'}), 400
        if max_workers < 1 or max_workers > 4:
            return jsonify({'error': 'max_workers must be between 1 and 4'}), 400

        df = pd.DataFrame(rows)
        ok, err = validate_df(df, min_rows=10, context='benchmark')
        if not ok:
            return jsonify({'error': err}), 400
        if target_col not in df.columns:
            return jsonify({'error': f'Target column "{target_col}" not found'}), 400

        # Never include target as feature
        all_feature_cols = [c for c in df.columns if c != target_col]
        if not feature_cols:
            feature_cols = all_feature_cols
        else:
            unknown_features = [col for col in feature_cols if col not in all_feature_cols]
            if unknown_features:
                return jsonify({'error': f'Unknown or invalid feature columns: {unknown_features}'}), 400

        if not feature_cols:
            return jsonify({'error': 'No valid feature columns provided'}), 400

        if task_type not in ('auto', 'classification', 'regression'):
            return jsonify({'error': 'task_type must be auto, classification, or regression'}), 400
        df = df.dropna(subset=[target_col]).copy()
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        for col in X.select_dtypes(include=['number']).columns:
            X[col] = pd.to_numeric(X[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
        usable_rows = X.notna().any(axis=1)
        X = X.loc[usable_rows].copy()
        y = y.loc[usable_rows].copy()
        df = df.loc[usable_rows].copy()
        if len(X) < 10:
            return jsonify({'error': 'Benchmarking requires at least 10 rows with usable feature values'}), 400

        # Identify column types for preprocessing
        numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
        categorical_cols = [c for c in feature_cols if c not in numeric_cols]
        numeric_cols = [c for c in numeric_cols if X[c].notna().any()]
        categorical_cols = [c for c in categorical_cols if X[c].notna().any()]
        feature_cols = numeric_cols + categorical_cols
        if not feature_cols:
            return jsonify({'error': 'No feature columns contain usable values'}), 400
        X = X[feature_cols]

        # Build preprocessing pipeline (fit inside each CV fold — no leakage)
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, max_categories=50))
        ])
        preprocessor = ColumnTransformer(transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ], remainder='drop')

        if task_type == 'auto':
            y_numeric = pd.to_numeric(y, errors='coerce')
            numeric_mask = y_numeric.notna() & np.isfinite(y_numeric.to_numpy(dtype=float))
            numeric_ratio = float(numeric_mask.mean()) if len(y_numeric) else 0.0
            task_type = 'classification' if (y.nunique() <= 10 or numeric_ratio < 0.8) else 'regression'

        if task_type == 'classification':
            y_enc = LabelEncoder().fit_transform(y.astype(str))
            class_counts = pd.Series(y_enc).value_counts()
            if len(class_counts) < 2:
                return jsonify({'error': 'Classification benchmarking requires at least two target classes'}), 400
            min_class_count = int(class_counts.min())
            cv_n = max(2, min(3, len(df) // 50))
            if min_class_count < 2:
                return jsonify({'error': 'Classification benchmarking requires at least two observations in every target class'}), 400
            cv_n = min(cv_n, min_class_count)
            scoring = 'accuracy'
            base_models = {
                'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
                'Logistic Regression': LogisticRegression(max_iter=300, random_state=42),
                'SVM': SVC(random_state=42),
            }
        else:
            # Invalid regression targets are not observations: exclude them rather than
            # silently converting malformed values to a real target value of zero.
            y_numeric = pd.to_numeric(y, errors='coerce')
            valid_target = y_numeric.notna() & np.isfinite(y_numeric.to_numpy(dtype=float))
            if int(valid_target.sum()) < 10:
                return jsonify({'error': 'Regression benchmarking requires at least 10 rows with finite numeric target values'}), 400
            X = X.loc[valid_target].copy()
            df = df.loc[valid_target].copy()
            y_enc = y_numeric.loc[valid_target].to_numpy(dtype=float)
            cv_n = max(2, min(3, len(df) // 50))
            scoring = 'r2'
            base_models = {
                'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
                'Gradient Boosting': GradientBoostingRegressor(n_estimators=50, random_state=42),
                'Ridge Regression': Ridge(),
                'Lasso Regression': Lasso(),
            }

        # Deterministic shuffled folds prevent source-row ordering from
        # distorting benchmark cross-validation scores.
        if task_type == 'classification':
            cv_splitter = StratifiedKFold(n_splits=cv_n, shuffle=True, random_state=42)
        else:
            cv_splitter = KFold(n_splits=cv_n, shuffle=True, random_state=42)

        results = []
        for mname, model in base_models.items():
            # Wrap in pipeline: preprocess inside each CV fold
            pipe = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
            t0 = time.time()
            try:
                pipe.fit(X, y_enc)
                fit_t = round(time.time() - t0, 4)
            except Exception as e:
                logger.exception(f'benchmark fit error for {mname}')
                results.append({
                    'model': mname, 'fit_time_s': 0, 'predict_time_s': 0,
                    'cv_score': None, 'cv_std': None,
                    'rows_per_second': 0, 'error': str(e)
                })
                continue

            t0 = time.time()
            try:
                pipe.predict(X.iloc[:100])
                pred_t = round(time.time() - t0, 4)
            except Exception:
                pred_t = 0

            try:
                scores = cross_val_score(pipe, X, y_enc, cv=cv_splitter, scoring=scoring, n_jobs=max_workers)
                cv_mean, cv_std = round(float(scores.mean()), 4), round(float(scores.std()), 4)
                cv_failed = False
            except Exception as e:
                logger.exception(f'benchmark CV error for {mname}')
                cv_mean, cv_std = None, None
                cv_failed = True

            results.append({
                'model': mname, 'fit_time_s': fit_t, 'predict_time_s': pred_t,
                'cv_score': cv_mean, 'cv_std': cv_std,
                'cv_failed': cv_failed,
                'rows_per_second': int(len(X) / fit_t) if fit_t > 0 else 0,
            })

        # Sort: failed models last, then by score descending
        results.sort(key=lambda x: (x['cv_score'] is None, -(x['cv_score'] or 0)))
        return jsonify({
            'results': results,
            'best_model': results[0]['model'] if results and results[0]['cv_score'] is not None else None,
            'task_type': task_type, 'n_rows': len(df), 'n_features': len(feature_cols), 'metric': scoring,
        })
    except Exception as e:
        logger.exception('benchmark error')
        return jsonify({'error': 'Internal server error'}), 500


# ── Causal Inference (ATE via IPW + regression) ───────────────────────────────
@app.route('/causal', methods=['POST'])
def causal():
    try:
        from sklearn.linear_model import LogisticRegression, LinearRegression
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({'error': 'Request body must be a JSON object'}), 400
        rows = body.get('rows', [])
        if not isinstance(rows, list) or not rows or any(not isinstance(row, dict) for row in rows):
            return jsonify({'error': 'rows must be a non-empty array of objects'}), 400
        treatment_col = body.get('treatment_col', '')
        outcome_col = body.get('outcome_col', '')
        if not isinstance(treatment_col, str) or not isinstance(outcome_col, str) or not treatment_col or not outcome_col or treatment_col == outcome_col:
            return jsonify({'error': 'treatment_col and outcome_col must be different column names'}), 400
        control_cols = body.get('control_cols')

        df = pd.DataFrame(rows)
        ok, err = validate_df(df, min_rows=20, context='causal')
        if not ok:
            return jsonify({'error': err}), 400
        if treatment_col not in df.columns:
            return jsonify({'error': f'Treatment column "{treatment_col}" not found'}), 400
        if outcome_col not in df.columns:
            return jsonify({'error': f'Outcome column "{outcome_col}" not found'}), 400

        df = df.dropna(subset=[treatment_col, outcome_col]).copy()
        if control_cols is None:
            control_cols = [c for c in df.columns if c not in [treatment_col, outcome_col]]
        elif not isinstance(control_cols, list):
            return jsonify({'error': 'control_cols must be an array'}), 400
        # An explicitly empty list means an unadjusted estimate; do not silently
        # repopulate it with every remaining column. Reject misspelled controls
        # instead of silently changing the adjustment set.
        invalid_controls = [col for col in control_cols if not isinstance(col, str) or col not in df.columns or col in (treatment_col, outcome_col)]
        if invalid_controls:
            return jsonify({'error': f'Unknown or invalid control columns: {invalid_controls}'}), 400
        if len(set(control_cols)) != len(control_cols):
            return jsonify({'error': 'control_cols must not contain duplicates'}), 400

        # Validate treatment is binary
        t_vals = pd.to_numeric(df[treatment_col], errors='coerce')
        valid_t = t_vals.dropna()
        unique_t = sorted(valid_t.unique())
        if len(unique_t) != 2:
            return jsonify({'error': f'Treatment column must be binary (exactly 2 unique values), found {len(unique_t)}'}), 400
        T = (t_vals == unique_t[1]).astype(int).values  # Second unique value = treated

        # Validate outcome is numeric and finite; infinities are not valid observations.
        Y_raw = pd.to_numeric(df[outcome_col], errors='coerce')
        valid_outcome = Y_raw.notna() & np.isfinite(Y_raw.to_numpy(dtype=float))
        if valid_outcome.sum() < 20:
            return jsonify({'error': 'Outcome column has too few valid finite numeric values'}), 400

        # Keep only rows with valid treatment and outcome
        valid_mask = t_vals.notna() & valid_outcome
        df_valid = df[valid_mask].copy()
        T = T[valid_mask]
        Y = Y_raw[valid_mask].to_numpy(dtype=float)

        t_mask = T == 1
        c_mask = T == 0
        n_treated = int(t_mask.sum())
        n_control = int(c_mask.sum())

        if len(Y) < 20 or n_treated < 2 or n_control < 2:
            return jsonify({'error': 'Causal inference requires at least 20 valid rows and at least 2 observations in each treatment group'}), 400

        naive_ate = round(float(Y[t_mask].mean() - Y[c_mask].mean()), 4)

        ipw_ate, reg_ate = naive_ate, naive_ate
        ipw_failed, reg_failed = False, False
        ps_mean_treated, ps_mean_control = None, None

        if control_cols:
            identifier_like_controls = [
                col for col in control_cols
                if (col.lower() in ('id', 'uuid', 'guid') or col.lower().endswith(('_id', '_uuid', '_guid', '_key')))
                and df_valid[col].nunique(dropna=True) > max(50, int(len(df_valid) * 0.5))
            ]
            if identifier_like_controls:
                return jsonify({
                    'error': 'Identifier-like control columns should not be used as confounders. Exclude these columns: ' + ', '.join(identifier_like_controls[:10])
                }), 400
            # Encode nominal covariates as one-hot columns; ordinal LabelEncoder
            # would impose a false numeric ordering on categories.
            Xc = df_valid[control_cols].copy()
            categorical_cols = []
            for col in Xc.columns:
                is_categorical = (
                    not pd.api.types.is_numeric_dtype(Xc[col])
                    or pd.api.types.is_bool_dtype(Xc[col])
                    or Xc[col].nunique(dropna=True) <= 10
                )
                if is_categorical:
                    categorical_cols.append(col)
                    Xc[col] = Xc[col].astype('string').fillna('__MISSING__').astype(str)
                else:
                    Xc[col] = pd.to_numeric(Xc[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
                    median = Xc[col].median()
                    Xc[col] = Xc[col].fillna(median if pd.notna(median) else 0)
            high_cardinality = [
                col for col in categorical_cols
                if Xc[col].nunique(dropna=True) > 50
            ]
            if high_cardinality:
                return jsonify({
                    'error': 'Causal inference cannot safely one-hot encode high-cardinality control columns. Exclude or group these columns: ' + ', '.join(high_cardinality[:10])
                }), 400
            Xc = pd.get_dummies(
                Xc, columns=categorical_cols, drop_first=True, dtype=float
            ).astype(float)
            Xc = Xc.to_numpy()

            # IPW estimation (independent of regression)
            try:
                prop = LogisticRegression(max_iter=200, random_state=42)
                prop.fit(Xc, T)
                ps_raw = prop.predict_proba(Xc)[:, 1]
                # Check overlap on UNCLIPPED scores — clipping would hide the problem
                if ps_raw.min() < 0.01 or ps_raw.max() > 0.99:
                    return jsonify({'error': 'Poor overlap: propensity scores near 0 or 1. Causal inference may be unreliable.'}), 400
                ps = np.clip(ps_raw, 0.05, 0.95)
                ps_mean_treated = round(float(ps[T == 1].mean()), 4) if (T == 1).any() else None
                ps_mean_control = round(float(ps[T == 0].mean()), 4) if (T == 0).any() else None

                w = T / ps - (1 - T) / (1 - ps)
                ipw_ate = round(float((w * Y).mean()), 4)
            except Exception as e:
                logger.exception(f'causal IPW error: {e}')
                ipw_failed = True

            # Regression adjustment (independent of IPW)
            try:
                Xf = np.column_stack([Xc, T.reshape(-1, 1)])
                om = LinearRegression(); om.fit(Xf, Y)
                Xt1 = np.column_stack([Xc, np.ones((len(Xc), 1))])
                Xt0 = np.column_stack([Xc, np.zeros((len(Xc), 1))])
                reg_ate = round(float((om.predict(Xt1) - om.predict(Xt0)).mean()), 4)
            except Exception as e:
                logger.exception(f'causal regression error: {e}')
                reg_failed = True

        ipw_performed = bool(control_cols) and not ipw_failed
        regression_performed = bool(control_cols) and not reg_failed

        # Bootstrap CI matching the reported estimator (prefer IPW, then regression, then naive)
        rng = np.random.RandomState(42)
        boot = []
        use_ipw = ipw_performed
        use_reg = regression_performed
        n_ipw_success = 0
        n_reg_success = 0
        n_naive_success = 0
        n_skipped = 0
        for _ in range(300):
            idx = rng.choice(len(df_valid), len(df_valid), replace=True)
            tb, yb = T[idx], Y[idx]
            if tb.sum() > 0 and (1 - tb).sum() > 0:
                if use_ipw:
                    # Bootstrap IPW ATE
                    try:
                        prop_b = LogisticRegression(max_iter=200, random_state=42)
                        Xcb = Xc[idx]
                        prop_b.fit(Xcb, tb)
                        ps_b_raw = prop_b.predict_proba(Xcb)[:, 1]
                        # Check overlap on unclipped bootstrap scores
                        if ps_b_raw.min() < 0.01 or ps_b_raw.max() > 0.99:
                            n_skipped += 1
                            continue  # Skip this replicate — poor overlap
                        ps_b = np.clip(ps_b_raw, 0.05, 0.95)
                        w_b = tb / ps_b - (1 - tb) / (1 - ps_b)
                        boot.append(float((w_b * yb).mean()))
                        n_ipw_success += 1
                    except Exception:
                        n_skipped += 1
                        continue  # Skip failed replicate — do not contaminate with naive
                elif use_reg:
                    # Bootstrap regression-adjusted ATE
                    try:
                        Xcb = Xc[idx]
                        om_b = LinearRegression()
                        Xfb = np.column_stack([Xcb, tb.reshape(-1, 1)])
                        om_b.fit(Xfb, yb)
                        Xt1b = np.column_stack([Xcb, np.ones((len(Xcb), 1))])
                        Xt0b = np.column_stack([Xcb, np.zeros((len(Xcb), 1))])
                        boot.append(float((om_b.predict(Xt1b) - om_b.predict(Xt0b)).mean()))
                        n_reg_success += 1
                    except Exception:
                        n_skipped += 1
                        continue  # Skip failed replicate
                else:
                    boot.append(yb[tb == 1].mean() - yb[tb == 0].mean())
                    n_naive_success += 1

        MIN_BOOTSTRAP_REPLICATES = 50
        if len(boot) >= MIN_BOOTSTRAP_REPLICATES:
            ci_low = round(float(np.percentile(boot, 2.5)), 4)
            ci_high = round(float(np.percentile(boot, 97.5)), 4)
            ci_method = 'bootstrap_ipw' if use_ipw else ('bootstrap_regression' if use_reg else 'bootstrap_naive')
            ci_replicates = len(boot)
            ci_skipped = n_skipped
        elif len(boot) > 0:
            # Too few replicates for a defensible CI — report as unavailable
            ci_low, ci_high = None, None
            ci_method = 'insufficient_replicates'
            ci_replicates = len(boot)
            ci_skipped = n_skipped
        else:
            ci_low, ci_high = None, None
            ci_method = 'none'
            ci_replicates = 0
            ci_skipped = n_skipped

        cov_balance = []
        for col in control_cols[:8]:
            if col not in df_valid.columns:
                continue
            series = df_valid[col]
            if pd.api.types.is_numeric_dtype(series):
                vals = pd.to_numeric(series, errors='coerce').replace([np.inf, -np.inf], np.nan)
                median = vals.median()
                vals = vals.fillna(median if pd.notna(median) else 0).to_numpy(dtype=float)
                treated_vals, control_vals = vals[t_mask], vals[c_mask]
                tm, cm = float(treated_vals.mean()), float(control_vals.mean())
                pooled_sd = float(np.sqrt((treated_vals.var(ddof=1) + control_vals.var(ddof=1)) / 2)) if len(treated_vals) > 1 and len(control_vals) > 1 else 0.0
                std_diff = (tm - cm) / pooled_sd if pooled_sd > 0 else (0.0 if tm == cm else float('inf'))
                cov_balance.append({
                    'covariate': col, 'treated_mean': round(tm, 4), 'control_mean': round(cm, 4),
                    'std_diff': round(std_diff, 4) if np.isfinite(std_diff) else None,
                    'balanced': bool(abs(std_diff) < 0.1),
                })
            else:
                categories = series.astype('string').fillna('__MISSING__').astype(str)
                category_diffs = {}
                for category in categories.unique():
                    indicator = (categories == category).to_numpy(dtype=float)
                    treated_rate, control_rate = float(indicator[t_mask].mean()), float(indicator[c_mask].mean())
                    treated_var = float(indicator[t_mask].var(ddof=1)) if n_treated > 1 else 0.0
                    control_var = float(indicator[c_mask].var(ddof=1)) if n_control > 1 else 0.0
                    pooled_sd = float(np.sqrt((treated_var + control_var) / 2))
                    diff = (treated_rate - control_rate) / pooled_sd if pooled_sd > 0 else (0.0 if treated_rate == control_rate else float('inf'))
                    category_diffs[str(category)] = round(diff, 4) if np.isfinite(diff) else None
                max_abs_diff = max((abs(v) for v in category_diffs.values() if v is not None), default=float('inf'))
                cov_balance.append({
                    'covariate': col, 'category_std_diffs': category_diffs,
                    'std_diff': round(max_abs_diff, 4) if np.isfinite(max_abs_diff) else None,
                    'balanced': bool(max_abs_diff < 0.1),
                })

        direction = 'positive' if naive_ate > 0 else ('negative' if naive_ate < 0 else 'neutral')
        interp = (f'Estimated causal effect of "{treatment_col}" on "{outcome_col}": {naive_ate:+.4f} '
                  f'(naive ATE, observational). ')

        if ipw_performed:
            interp += f'IPW-adjusted: {ipw_ate:+.4f}. '
        elif control_cols:
            interp += 'IPW adjustment failed. '
        else:
            interp += 'No control variables supplied; IPW adjustment was not performed. '

        if regression_performed:
            interp += f'Regression-adjusted: {reg_ate:+.4f}. '
        elif control_cols:
            interp += 'Regression adjustment failed. '
        else:
            interp += 'No control variables supplied; regression adjustment was not performed. '

        if ci_low is not None and ci_high is not None:
            interp += f'95% CI (bootstrap): [{ci_low:+.4f}, {ci_high:+.4f}]. '
        else:
            interp += '95% CI (bootstrap): unavailable (insufficient valid replicates). '
        interp += f'Effect is {direction}. '
        interp += '⚠️ This is observational data — association does not imply causation. Results depend on unconfoundedness assumption.'

        return jsonify({
            'treatment_col': treatment_col, 'outcome_col': outcome_col,
            'n_treated': n_treated, 'n_control': n_control,
            'ate_estimates': {
                'naive_ate': naive_ate,
                'ipw_ate': ipw_ate if ipw_performed else None,
                'regression_ate': reg_ate if regression_performed else None,
                'ipw_performed': ipw_performed,
                'regression_performed': regression_performed,
                'ipw_failed': ipw_failed,
                'reg_failed': reg_failed,
            },
            'confidence_interval': {'lower': ci_low, 'upper': ci_high, 'level': 0.95, 'method': ci_method},
            'effect_direction': direction,
            'propensity_score': {
                'mean_treated': ps_mean_treated,
                'mean_control': ps_mean_control,
            },
            'covariate_balance': cov_balance,
            'interpretation': interp,
        })
    except Exception as e:
        logger.exception('causal error')
        return jsonify({'error': 'Internal server error'}), 500

